"""GT used exclusively for diagnostics; never imported into proposal selection."""
from bank_update import patches

def evaluate_bank(clean, bank, previous_bank=None, patch_size=9, anchors=1024, seed=991, threshold=10/255):
    import torch
    with torch.no_grad():
        features=patches(clean,patch_size);n=len(features);k=bank.shape[1]
        ids=torch.randperm(n,generator=torch.Generator().manual_seed(seed))[:min(n,anchors)]
        selected=bank[ids];anchor=features[ids]
        selfmask=selected==ids[:,None]
        duplicate=torch.zeros_like(selfmask)
        for col in range(1,k): duplicate[:,col]=(selected[:,col,None]==selected[:,:col]).any(1)
        valid=~(selfmask|duplicate)
        error=((features[selected]-anchor[:,None])**2).mean(-1).sqrt()
        good=error<=threshold
        texture=anchor.std(1,unbiased=False)>.03
        def mean(x,mask): return float(x[mask].float().mean()) if mask.any() else None
        persistence=None
        if previous_bank is not None:
            old=previous_bank[ids]
            olderror=((features[old]-anchor[:,None])**2).mean(-1).sqrt()
            bad=(olderror>threshold)&(old!=ids[:,None])
            for col in range(1,k): bad[:,col] &= ~(old[:,col,None]==old[:,:col]).any(1)
            retained=(old[:,:,None]==selected[:,None,:]).any(-1)
            persistence=mean(retained,bad)
        return dict(match_precision=mean(good,valid),match_rmse=mean(error,valid),
                    texture_precision=mean(good,valid&texture[:,None]),flat_precision=mean(good,valid&~texture[:,None]),
                    self_match_rate=float(selfmask.float().mean()),duplicate_rate=float(duplicate.float().mean()),
                    evaluated_matches=int(valid.sum()),sampled_anchors=len(ids),match_threshold=threshold,
                    bad_match_persistence=persistence)
