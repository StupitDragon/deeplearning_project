"""Candidate reliability from noisy input and detached guides only. No GT API."""
import time

POLICY = dict(margin=.10, improvement=.05, variance_ratio_min=.5, variance_ratio_max=2.,
              min_signal_variance=(5/255)**2, texture_retention=.25, epsilon=1e-8,
              preserve_fraction=.5, ema_decay=.9, reciprocal_rank=16)

def confidence_gate(margin, stable, reciprocal, variance_ratio, improvement, texture_safe):
    return ((margin >= POLICY['margin']) & stable & reciprocal &
            (variance_ratio >= POLICY['variance_ratio_min']) &
            (variance_ratio <= POLICY['variance_ratio_max']) &
            (improvement >= POLICY['improvement']) & texture_safe)

def luminance(x):
    if x.shape[1]==1: return x
    return .299*x[:,0:1]+.587*x[:,1:2]+.114*x[:,2:3]

def patches(x, size):
    import torch.nn.functional as F
    return F.unfold(luminance(x),size,padding=size//2).squeeze(0).t().contiguous()

def flat_bank(coords, width):
    return (coords[...,0]*width+coords[...,1]).reshape(-1,coords.shape[-2]).long()

def coordinate_bank(bank, height, width):
    import torch
    return torch.stack((bank//width,bank%width),dim=-1).reshape(1,height,width,bank.shape[1],2)

def propose(noisy, guide, previous, original, current, noise_sigma, spatial_sigma, seed,
            candidates=1024, patch_size=9, batch=64, compute_confidence=True):
    import torch
    start=time.perf_counter()
    with torch.no_grad():
        h,w=noisy.shape[-2:]; n=h*w;k=original.shape[1];half=k//2
        generator=torch.Generator(device='cpu').manual_seed(seed)
        a=patches(guide.detach(),patch_size);b=patches(previous.detach(),patch_size)
        observed=patches(noisy.detach(),patch_size)
        avar=a.var(dim=1,unbiased=False);bvar=b.var(dim=1,unbiased=False)
        signal=(observed.var(dim=1,unbiased=False)-(noise_sigma/255)**2*(.299**2+.587**2+.114**2)).clamp_min(0)
        safe=~((signal>POLICY['min_signal_variance'])&(avar<POLICY['texture_retention']*signal))
        coords=torch.empty(n,half,dtype=torch.long);scores=torch.empty(n,half)
        margin=torch.empty(n,half);stable=torch.empty(n,half,dtype=torch.bool)
        improvement=torch.empty(n,half);graph=torch.empty(n,min(16,candidates),dtype=torch.long)
        for first in range(0,n,batch):
            end=min(n,first+batch);ids=torch.arange(first,end);nb=end-first
            dr=torch.randn(nb,candidates-k,generator=generator)*spatial_sigma
            dc=torch.randn(nb,candidates-k,generator=generator)*spatial_sigma
            rr=(ids[:,None]//w+dr).round().long().clamp(0,h-1)
            cc=(ids[:,None]%w+dc).round().long().clamp(0,w-1)
            pool=torch.cat((original[first:end],rr*w+cc),dim=1).sort(dim=1).values
            valid=pool!=ids[:,None]
            valid[:,1:] &= pool[:,1:]!=pool[:,:-1]
            da=(a[pool]-a[ids,None]).abs().mean(dim=-1)
            db=(b[pool]-b[ids,None]).abs().mean(dim=-1)
            cost=(da+db)*.5
            cost=cost.masked_fill(~valid,float('inf'))
            gv,gi=cost.topk(graph.shape[1],largest=False,dim=1)
            graph[first:end]=pool.gather(1,gi)
            previous_top=pool.gather(1,db.masked_fill(~valid,float('inf')).topk(graph.shape[1],largest=False,dim=1).indices)
            protected=(pool[:,:,None]==original[first:end,None,:half]).any(dim=-1)
            proposal_cost=cost.masked_fill(protected,float('inf'))
            cv,ci=proposal_cost.topk(half,largest=False,dim=1)
            chosen=pool.gather(1,ci)
            if not torch.isfinite(cv).all():
                raise ValueError('Not enough distinct non-self candidates; increase pool/image size')
            coords[first:end]=chosen;scores[first:end]=cv
            boundary=gv[:,-1,None]
            margin[first:end]=torch.where(torch.isfinite(boundary),(boundary-cv)/(boundary+1e-8),torch.zeros_like(cv))
            stable[first:end]=(chosen[:,:,None]==previous_top[:,None,:]).any(-1)
            old=current[first:end,half:]
            oldcost=((a[old]-a[ids,None]).abs().mean(-1)+(b[old]-b[ids,None]).abs().mean(-1))*.5
            improvement[first:end]=(oldcost-cv)/(oldcost+1e-8)
        matching_seconds=time.perf_counter()-start;filter_start=time.perf_counter()
        reciprocal=torch.zeros(n,half,dtype=torch.bool)
        if compute_confidence:
            for first in range(0,n,512):
                end=min(n,first+512)
                reciprocal[first:end]=(graph[coords[first:end]]==torch.arange(first,end)[:,None,None]).any(-1)
        ratio=(avar[coords]+1e-8).sqrt()/(avar[:,None]+1e-8).sqrt()
        ratio=torch.where((avar[coords]<1e-6)&(avar[:,None]<1e-6),torch.ones_like(ratio),ratio)
        texture_safe=safe[:,None].expand(-1,half)
        accept=confidence_gate(margin,stable,reciprocal,ratio,improvement,texture_safe) if compute_confidence else torch.ones(n,half,dtype=torch.bool)
        return dict(coords=coords,scores=scores,accept=accept,matching_seconds=matching_seconds,
                    filter_seconds=time.perf_counter()-filter_start,
                    confidence_map=accept.float().mean(1).reshape(h,w),
                    diagnostics=dict(margin_pass=float((margin>=.1).float().mean()),temporal_pass=float(stable.float().mean()),
                                     reciprocal_pass=float(reciprocal.float().mean()) if compute_confidence else None,
                                     texture_safe=float(safe.float().mean()),improvement_pass=float((improvement>=.05).float().mean()),
                                     proposed_confidence_pass=float(accept.float().mean())))

def apply_update(original, current, proposal, mode):
    import torch
    if mode=='fixed': return current.clone(),dict(replaced_slots=0,replacement_rate=0.,accepted_proposals=0,acceptance_rate=0.)
    bank=current.clone();half=bank.shape[1]//2;bank[:,:half]=original[:,:half]
    accepted=0
    for col in range(half):
        slot=half+col;candidate=proposal['coords'][:,col]
        wanted=proposal['accept'][:,col] if mode=='confidence' else torch.ones(len(bank),dtype=torch.bool)
        # Conservatively avoid every retained coordinate, including later mutable slots.
        conflict=(bank==candidate[:,None]).any(dim=1)
        take=wanted & ~conflict
        bank[take,slot]=candidate[take];accepted+=int(take.sum())
    changed=int((bank!=current).sum());count=bank.numel();capacity=len(bank)*half
    return bank,dict(replaced_slots=changed,replacement_rate=changed/count,
                     accepted_proposals=accepted,acceptance_rate=accepted/capacity)
