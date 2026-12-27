"""Paired confidence-bank experiment; unchanged official losses/noisy targets."""
import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from monitor import ROOT, RUNS, write_status, read_records
from bank_update import POLICY, propose, apply_update, flat_bank, coordinate_bank
from bank_eval import evaluate_bank

ARMS=('fixed','unfiltered','confidence')

def state_fingerprint(value):
    import torch
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str): h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x: visit(v)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sigma',type=int,default=50)
    parser.add_argument('--limit',type=int,default=24)
    parser.add_argument('--seed',type=int,default=3407)
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--warmup',type=int,default=500)
    parser.add_argument('--update-every',type=int,default=250)
    parser.add_argument('--ema-every',type=int,default=50)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if not 0<args.warmup<args.steps: raise ValueError('warmup must be within training budget')
    name=f'innovation-v1-sigma{args.sigma}'+('-smoke' if args.smoke else '')
    job=RUNS/name;job.mkdir(parents=True,exist_ok=True)
    status=dict(kind='innovation',title='置信度像素库更新 · 三组配对实验',state='loading',image_count=args.limit,
                image_index=0,step=0,total_steps=args.steps,arm='warmup',completed_arms=0,run_id=name)
    def update(**kw):
        status.update(kw);status['updated_at']=time.time();write_status(job/'status.json',status)
    def append(path,row):
        with path.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    update(message='加载实验配置')
    try:
        import torch
        import numpy as np
        from PIL import Image
        from torchvision.transforms.functional import to_tensor,center_crop
        from torchvision.utils import save_image
        from dataset_check import validate_kodak_dimensions
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        sys.path.insert(0,str(ROOT/'upstream'));import denoise_syn as official
        crop=32 if args.smoke else 256
        patch=3 if args.smoke else 9
        candidates=64 if args.smoke else 1024
        batch=8 if args.smoke else 64
        eval_anchors=64 if args.smoke else 1024
        updates=list(range(args.warmup,args.steps,args.update_every))
        config=dict(version=1,**vars(args),crop=crop,patch_size=patch,candidates=candidates,anchor_batch=batch,
                    K=8,preserved_slots=4,update_steps=updates,policy=POLICY,arms=ARMS,
                    optimizer='AdamW',lr=.001,milestones=[500,1000],gamma=.5,eval_anchors=eval_anchors,
                    match_rmse_threshold=10/255,texture_eval_std_threshold=.03,
                    precision_definition='unique non-self clean-luminance patch RMSE <= 10/255',
                    single_seed_exploratory=True,torch=torch.__version__,device='cpu',
                    arm_order_rule='rotate fixed/unfiltered/confidence by (image_index+1)%3',
                    spatial_sigma=15 if args.sigma>25 else 10,
                    candidate_generator='local CPU generator; seed=seed+image_index*10000+update_step',
                    methods_note='both updating arms pin original4/8 and share proposals; confidence uses reliability gates',
                    gt_usage='synthetic noise generation and diagnostics only; updater has no GT argument',
                    timing_note='warmup shared in computation, included once per arm effective cost; GT diagnostics timed separately')
        manifest=job/'manifest.json'
        codefiles=['innovation_train.py','bank_update.py','bank_eval.py']
        hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in codefiles}
        upstream_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'upstream').glob('*.py')}
        input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'datasets/Kodak24').glob('kodim*.png'))[:args.limit]}
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            if (saved['config']!=json.loads(json.dumps(config)) or saved['code_hashes']!=hashes or
                saved['upstream_hashes']!=upstream_hashes or saved['input_hashes']!=input_hashes):
                raise RuntimeError('Immutable run configuration/code changed; create a new run version')
        else:
            write_status(manifest,dict(config=config,code_hashes=hashes,created_at=time.time(),
                                      upstream_hashes=upstream_hashes,input_hashes=input_hashes,
                                      dataset_manifest_hash=hashlib.sha256((ROOT/'dataset-manifest.json').read_bytes()).hexdigest()))
            frozen=job/'source';frozen.mkdir(exist_ok=True)
            for filename in codefiles:(frozen/filename).write_bytes((ROOT/filename).read_bytes())
        update(config=config)
        images=sorted((ROOT/'datasets/Kodak24').glob('kodim*.png'))[:args.limit]
        if len(images)!=args.limit:raise RuntimeError('Incomplete Kodak dataset')
        for image in images:validate_kodak_dimensions(image)
        summary_path=job/'summary.json';summary=json.loads(summary_path.read_text()) if summary_path.exists() else []
        completed={(r['image'],r['arm']) for r in summary}
        update(completed_arms=len(summary))
        def checkpoint(path,state):
            torch.save(state,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
        def objects(state=None):
            model=official.network(3);opt=torch.optim.AdamW(model.parameters(),lr=.001)
            sch=torch.optim.lr_scheduler.MultiStepLR(opt,[500,1000],gamma=.5)
            if state:
                model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sch.load_state_dict(state['scheduler'])
                torch.set_rng_state(state['rng'])
            return model,opt,sch
        def pack(model,opt,sch,step,bank,original,guide,previous,timing,applied,events):
            return dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                        step=step,bank=bank,original=original,guide=guide,previous=previous,timing=timing,
                        applied_update_steps=applied,events=events)
        def infer_guide(model,noisy,guide):
            t=time.perf_counter();model.eval()
            with torch.no_grad():pred=(noisy-model(noisy)).clamp(0,1).detach()
            return (pred if guide is None else guide*.9+pred*.1).detach(),time.perf_counter()-t
        for index,image in enumerate(images,1):
            if all((image.name,arm) in completed for arm in ARMS):continue
            image_dir=job/'images'/image.stem;image_dir.mkdir(parents=True,exist_ok=True)
            offset=(index+1)%3;order=ARMS[offset:]+ARMS[:offset]
            update(image=image.name,image_index=index,image_dir=f'images/{image.stem}',arm_order=list(order))
            seed=args.seed+index-1
            torch.manual_seed(seed);np.random.seed(seed)
            clean=center_crop(to_tensor(Image.open(image).convert('RGB')),[crop,crop]).unsqueeze(0)
            noisy=official.add_noise(clean,'gaussian',args.sigma)
            save_image(clean,image_dir/'clean.png');save_image(noisy,image_dir/'noisy.png')
            ds=official.content_aware_downsample_larger_region(noisy)
            warm=image_dir/'warmup.pt'
            if not warm.exists():
                update(state='building_bank',arm='warmup',step=0,message='构建共享原始像素库')
                partial=image_dir/'warmup-progress.pt'
                if partial.exists():
                    state=torch.load(partial,weights_only=False);model,opt,sch=objects(state)
                    bank=state['bank'];original=state['original'];guide=state['guide'];previous=state['previous']
                    begin=state['step'];timing=state['timing']
                else:
                    t=time.perf_counter()
                    coords=official.build_random_blank(noisy,patch,8,num_random_candidates_per_anchor=candidates,
                             similarity_metric='l1',anchor_processing_batch_size=batch,sigma=config['spatial_sigma'],device=noisy.device)
                    bank=flat_bank(coords,crop);original=bank.clone();model,opt,sch=objects()
                    guide=previous=None;begin=0
                    timing=dict(bank_seconds=time.perf_counter()-t,train_seconds=0.,guide_seconds=0.,update_seconds=0.,gt_eval_seconds=0.)
                update(state='warmup',arm='warmup',step=begin,message='三组共享预热；原始噪声像素作为伪样本')
                for step in range(begin,args.warmup):
                    t=time.perf_counter();a,b=official.random_noisy(noisy,coordinate_bank(bank,crop,crop),M=8)
                    d1,d2=ds[:2] if step%2==0 else ds[2:]
                    loss=official.train_pipeline(model,opt,d1,d2,a,b);sch.step();timing['train_seconds']+=time.perf_counter()-t
                    if (step+1)%args.ema_every==0 or step+1==args.warmup:
                        old=guide;guide,secs=infer_guide(model,noisy,guide);previous=old.clone() if old is not None else guide.clone()
                        timing['guide_seconds']+=secs
                        update(step=step+1,loss=loss)
                    if (step+1)%100==0 or step+1==args.warmup:
                        checkpoint(partial,pack(model,opt,sch,step+1,bank,original,guide,previous,timing,[],[]))
                checkpoint(warm,pack(model,opt,sch,args.warmup,bank,original,guide,previous,timing,[],[]))
                del model,opt,sch,bank,original,guide,previous
            for arm in order:
                if (image.name,arm) in completed:continue
                # Reload independent optimizer/momentum tensors at every fork.
                source=torch.load(warm,weights_only=False)
                fork_hash=state_fingerprint({k:source[k] for k in ['model','optimizer','scheduler','rng','guide','previous']})
                shared_timing=source['timing'].copy();original=source['original'].clone()
                branch=image_dir/(arm+'.pt');metrics_path=image_dir/(arm+'-metrics.jsonl')
                state=torch.load(branch,weights_only=False) if branch.exists() else source
                model,opt,sch=objects(state);bank=state['bank'];guide=state['guide'];previous=state['previous'];begin=state['step']
                applied=list(state['applied_update_steps']);events=list(state['events'])
                write_status(image_dir/(arm+'-events.json'),events)
                timing=state['timing'].copy() if branch.exists() else dict(bank_seconds=0.,train_seconds=0.,guide_seconds=0.,update_seconds=0.,gt_eval_seconds=0.)
                rows=[r for r in read_records(metrics_path) if r['step']<=begin]
                metrics_path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                branch_start=time.time()
                update(state='training',arm=arm,step=begin,message=f'{arm} 从同一 {args.warmup} 步检查点继续',events=events,fork_hash=fork_hash)
                def measure(step,loss=None):
                    t=time.perf_counter();psnr,denoised,ssim=official.test_pipeline(model,noisy,clean)
                    m=evaluate_bank(clean,bank,patch_size=patch,anchors=eval_anchors,seed=seed+717)
                    timing['gt_eval_seconds']+=time.perf_counter()-t
                    row=dict(image=image.name,arm=arm,step=step,loss=loss,psnr=float(psnr),ssim=float(ssim),
                             elapsed=sum(timing.values()),**m)
                    append(metrics_path,row);save_image(denoised,image_dir/(arm+'-tmp.png'))
                    (image_dir/(arm+'-tmp.png')).replace(image_dir/(arm+'-denoised.png'))
                    return row
                last=rows[-1] if rows else measure(begin)
                for step in range(begin,args.steps):
                    if step in updates and step not in applied:
                        oldbank=bank.clone();event=dict(image=image.name,arm=arm,step=step)
                        if arm=='fixed':event.update(update_seconds=0.,matching_seconds=0.,filter_seconds=0.,acceptance_rate=0.,replacement_rate=0.,replaced_slots=0)
                        else:
                            update(state='updating',step=step,message='匹配候选与可靠性筛选（不使用干净图）')
                            t=time.perf_counter()
                            proposals=propose(noisy,guide,previous,original,bank,args.sigma,config['spatial_sigma'],
                                      args.seed+index*10000+step,candidates=candidates,patch_size=patch,batch=batch,
                                      compute_confidence=arm=='confidence')
                            bank,stats=apply_update(original,bank,proposals,arm)
                            secs=time.perf_counter()-t;timing['update_seconds']+=secs
                            event.update(**stats,update_seconds=secs,matching_seconds=proposals['matching_seconds'],
                                         filter_seconds=proposals['filter_seconds'],diagnostics=proposals['diagnostics'])
                            save_image((bank[:,4:]!=oldbank[:,4:]).float().mean(1).reshape(1,crop,crop),image_dir/(arm+'-acceptance.png'))
                            del proposals
                        t=time.perf_counter();event.update(evaluate_bank(clean,bank,oldbank,patch_size=patch,anchors=eval_anchors,seed=seed+717))
                        timing['gt_eval_seconds']+=time.perf_counter()-t
                        events.append(event);applied.append(step)
                        checkpoint(branch,pack(model,opt,sch,step,bank,original,guide,previous,timing,applied,events))
                        write_status(image_dir/(arm+'-events.json'),events)
                        update(state='training',step=step,events=events,message=f'{arm} 更新完成；训练仍采样原始噪声图')
                        print('UPDATE '+json.dumps(event),flush=True)
                    t=time.perf_counter();a,b=official.random_noisy(noisy,coordinate_bank(bank,crop,crop),M=8)
                    d1,d2=ds[:2] if step%2==0 else ds[2:]
                    loss=official.train_pipeline(model,opt,d1,d2,a,b);sch.step();timing['train_seconds']+=time.perf_counter()-t
                    if (step+1)%args.ema_every==0:
                        old=guide;guide,secs=infer_guide(model,noisy,guide);previous=old.clone();timing['guide_seconds']+=secs
                    interval=2 if args.smoke else 50
                    if (step+1)%interval==0 or step+1==args.steps:
                        last=measure(step+1,loss)
                        update(state='training',step=step+1,current_metrics=last,events=events)
                        print('METRIC '+json.dumps(last),flush=True)
                    if (step+1)%100==0 or step+1==args.steps:
                        checkpoint(branch,pack(model,opt,sch,step+1,bank,original,guide,previous,timing,applied,events))
                if last['step']!=args.steps: last=measure(args.steps)
                final=dict(**{k:v for k,v in last.items() if k not in ('elapsed','loss')},
                           shared_timing=shared_timing,timing=timing,update_events=events,fork_hash=fork_hash,
                           branch_wall_seconds=time.time()-branch_start,
                           effective_seconds=shared_timing['bank_seconds']+shared_timing['train_seconds']+shared_timing['guide_seconds']+
                                             timing['train_seconds']+timing['guide_seconds']+timing['update_seconds'])
                summary.append(final);write_status(summary_path,summary);completed.add((image.name,arm))
                update(completed_arms=len(summary),message=f'{image.name} / {arm} 完成')
                print('ARM_COMPLETE '+json.dumps(final),flush=True)
                del model,opt,sch,state,source,bank,guide,previous
        update(state='completed',step=args.steps,completed_arms=len(summary),message='三组全量运行结束；请按配对结果判断效果')
    except Exception as exc:
        update(state='failed',message=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise

if __name__=='__main__':main()
