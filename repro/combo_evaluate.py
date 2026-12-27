"""CPU re-evaluation of archived predictions; never treats historical CSV as measurements."""
import argparse
from functools import lru_cache
import csv
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, features

JOBS=('g10','g25','g50','p10','p25','p50')
WEBP=features.check('webp')

def psnr(a,b):
    mse=float(np.mean((a-b)**2))
    return 10*math.log10(1/mse) if mse else float('inf')

def gauss_hp(x,s=1.5):
    h,w=x.shape[-2:]
    fy=np.fft.fftfreq(h)[:,None];fx=np.fft.fftfreq(w)[None,:]
    lp=np.exp(-2*np.pi**2*s**2*(fy**2+fx**2))[None]
    return x-np.fft.ifft2(np.fft.fft2(x,axes=(-2,-1))*lp,axes=(-2,-1)).real

def gain(x,g=1.05):
    return np.clip(x+(g-1)*gauss_hp(x),0,1)

def clipped_mean(signal,sigma):
    lo,hi=-signal/sigma,(1-signal)/sigma
    cdf=lambda a:np.array([.5*(1+math.erf(float(v)/math.sqrt(2))) for v in a])
    phi=lambda a:np.exp(-a*a/2)/math.sqrt(2*math.pi)
    return signal*(cdf(hi)-cdf(lo))+sigma*(phi(lo)-phi(hi))+1-cdf(hi)

@lru_cache(maxsize=3)
def inverse_lut(sigma):
    axis=np.linspace(0,1,4097)
    return clipped_mean(axis,sigma/255),axis

def h5(x,sigma):
    return np.clip(np.interp(x,*inverse_lut(sigma)),0,1).astype(np.float32)

def combine(predictions,job):
    consensus=np.mean(predictions,axis=0)
    if job.startswith('g'):
        combo=np.mean([h5(gain(p),int(job[1:])) for p in predictions],axis=0)
    else:
        combo=gain(consensus)
    return consensus,combo

def load_png(z,path):
    with Image.open(io.BytesIO(z.read(path))) as im:
        a=np.asarray(im.convert('RGB')).transpose(2,0,1).astype(np.float32)/255
    if a.shape!=(3,256,256):raise ValueError(f'Wrong image dimensions: {path}: {a.shape}')
    return a

def load_array(z,path):
    a=np.load(io.BytesIO(z.read(path)),allow_pickle=False)
    if a.shape==(1,3,256,256):a=a[0]
    elif a.shape==(256,256,3):a=a.transpose(2,0,1)
    if a.shape!=(3,256,256) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError(f'Invalid array {path}: {a.shape} / {a.dtype}')
    return a

def save_preview(path,a):
    path.parent.mkdir(parents=True,exist_ok=True)
    # Preview quantization is never fed back into numeric evaluation.
    preview=Image.fromarray((np.clip(a,0,1).transpose(1,2,0)*255+.5).astype(np.uint8))
    preview.save(path)
    if WEBP:preview.save(path.with_suffix('.webp'),quality=87,method=3)

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def publish(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
    tmp.replace(path)

def by_notes(row):
    result=dict(row)
    for metric in ('psnr','ssim'):
        result['combo_'+metric]=row['notes_'+metric]
        result['delta_'+metric]=row['notes_'+metric]-row['baseline_'+metric]
    result['policy']=('mean_gain_h5' if row['job'][0]=='g' else
                      'consensus_only' if row['job']=='p10' else 'consensus_then_gain_1.05')
    return result

def summarize(rows):
    delta=np.array([r['delta_psnr'] for r in rows]);rng=np.random.default_rng(20261214)
    lo,hi=np.percentile(rng.choice(delta,(20000,len(delta))).mean(1),[2.5,97.5])
    return dict(dataset=rows[0]['dataset'],job=rows[0]['job'],images=len(rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith(('_psnr','_ssim'))},
                wins=int((delta>0).sum()),median=float(np.median(delta)),ci_low=float(lo),ci_high=float(hi))

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--paper',required=True)
    p.add_argument('--output',required=True);args=p.parse_args()
    import torch
    torch.set_num_threads(2)
    paper=Path(args.paper).resolve();sys.path.insert(0,str(paper/'papers/ZS-HPD/upstream'))
    import utils as upstream_utils
    def ssim(a,b):
        ta=torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(0)
        tb=torch.from_numpy(np.ascontiguousarray(b)).float().unsqueeze(0)
        with torch.no_grad():return float(upstream_utils.ssim_torch(ta,tb))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True);started=time.time()
    rows=[];matrix=[];notes_matrix=[]
    def progress(state):
        publish(output/'progress.json',dict(state=state,processed=len(rows),groups=len(matrix),
                total=252,started=started,updated=time.time()))
    progress('verifying')
    with zipfile.ZipFile(args.inputs) as z:
        entries=set(z.namelist())
        input_manifest=json.loads(z.read('manifest.json')) if 'manifest.json' in entries else None
        if not input_manifest or len(input_manifest['files'])!=1440 or entries!=set(input_manifest['files'])|{'manifest.json'}:
            raise ValueError('Unexpected input inventory')
        verified_files=0
        if input_manifest:
            for name,record in input_manifest['files'].items():
                if hashlib.sha256(z.read(name)).hexdigest()!=record['sha256']:
                    raise ValueError(f'Input manifest hash mismatch: {name}')
                verified_files+=1
        for dataset,count,prefix in [('kodak',24,'kodim'),('mcmaster',18,'McM')]:
            for job in JOBS:
                group=[]
                for index in range(1,count+1):
                    image=f'{prefix}{index:02d}';folder=f'{dataset}/{job}/{image}/'
                    gt=load_png(z,folder+'clean.png')
                    if job.startswith('g'):
                        gt=gt.astype(np.float64)
                        predictions=[load_png(z,folder+f'r{r}.png').astype(np.float64) for r in range(3)]
                        baselines=predictions
                        noisy=load_array(z,folder+'noisy.npy') if folder+'noisy.npy' in entries else load_png(z,folder+'noisy.png')
                    else:
                        predictions=[load_array(z,folder+f'r{r}.npy') for r in range(3)]
                        baseline=load_array(z,folder+'orig.npy');baselines=[baseline]
                        noisy=load_array(z,folder+'noisy.npy');counts=noisy*int(job[1:])
                        if noisy.min()<0 or np.max(np.abs(counts-np.rint(counts)))>=2e-5:
                            raise ValueError(f'Poisson counts corrupted: {folder}')
                    for a in predictions+baselines:
                        if a.min()<0 or a.max()>1:raise ValueError(f'Prediction out of range: {folder}')
                    consensus,combo=combine(predictions,job)
                    baseline_psnr=float(np.mean([psnr(gt,a) for a in baselines]))
                    baseline_ssim=float(np.mean([ssim(gt,a) for a in baselines]))
                    slug=f'previews/{dataset}/{job}/{image}'
                    values={}
                    boosted=gain(consensus)
                    # Side-by-side check of the sequence in 说明.md and the frozen matrix.
                    notes=h5(boosted,int(job[1:])) if job[0]=='g' else consensus if job=='p10' else combo
                    for name,a in [('consensus',consensus),('combo',combo),('gain',boosted),('notes',notes)]:
                        values[name+'_psnr']=psnr(gt,a);values[name+'_ssim']=ssim(gt,a)
                    if not all(math.isfinite(v) for v in [*values.values(),baseline_psnr,baseline_ssim]):
                        raise ValueError('Nonfinite score '+folder)
                    row=dict(dataset='Kodak24' if dataset=='kodak' else 'McMaster18',job=job,image=image,
                             baseline_psnr=baseline_psnr,combo_psnr=values['combo_psnr'],
                             delta_psnr=values['combo_psnr']-baseline_psnr,baseline_ssim=baseline_ssim,
                             combo_ssim=values['combo_ssim'],delta_ssim=values['combo_ssim']-baseline_ssim,
                             consensus_psnr=values['consensus_psnr'],consensus_ssim=values['consensus_ssim'],
                             gain_psnr=values['gain_psnr'],gain_ssim=values['gain_ssim'],preview_slug=slug,
                             notes_psnr=values['notes_psnr'],notes_ssim=values['notes_ssim'],
                             policy='each_gain_then_h5_then_mean' if job.startswith('g') else 'consensus_then_gain_1.05',
                             baseline_preview_note='run0 preview; baseline score averages 3 single runs' if job.startswith('g') else 'orig seed0')
                    for name,a in [('clean',gt),('noisy',noisy),('baseline',baselines[0]),('consensus',consensus),('combo',combo),('notes',notes)]:
                        save_preview(output/slug/(name+'.png'),a)
                    rows.append(row);group.append(row)
                    if len(rows)%3==0:progress('running')
                m=summarize(group);matrix.append(m);print(json.dumps(m),flush=True)
                notes_matrix.append(summarize([by_notes(r) for r in group]))
    if len(rows)!=252:raise RuntimeError(f'Expected252, got{len(rows)}')
    reference=paper/'deliverables/combo-innovations-2026-12-13/mcmaster/results/matrix.csv'
    historical={}
    if reference.exists():
        with reference.open(encoding='utf-8-sig',newline='') as f:
            historical={(r['dataset'],r['job']):r for r in csv.DictReader(f)}
    audit=[]
    for m in matrix:
        ref=historical.get((m['dataset'],m['job']))
        diffs={k:m[k]-float(ref[k]) for k in ['baseline_psnr','combo_psnr','baseline_ssim','combo_ssim']} if ref else {}
        audit.append(dict(dataset=m['dataset'],job=m['job'],historical_available=bool(ref),differences=diffs,
                          within_tolerance=all(abs(v)<(2e-5 if 'psnr' in k else 2e-6) for k,v in diffs.items()) if ref else None))
    write_csv(output/'per_image.csv',rows);write_csv(output/'matrix.csv',matrix)
    write_csv(output/'notes_per_image.csv',[by_notes(r) for r in rows])
    write_csv(output/'notes_matrix.csv',notes_matrix)
    original=reference.with_name('per_image.csv')
    with original.open(encoding='utf-8-sig',newline='') as f:
        refrows={(r['dataset'],r['job'],r['image']):r for r in csv.DictReader(f)}
    if len(refrows)!=252:raise ValueError('Invalid reference sample count')
    maxima={key:max(abs(float(refrows[r['dataset'],r['job'],r['image']][key])-r[key])
                    for r in rows) for key in ('baseline_psnr','baseline_ssim','combo_psnr','combo_ssim')}
    summary=dict(state='completed',kind='archived_prediction_reevaluation',images=252,conditions=12,
                 elapsed_seconds=time.time()-started,input_zip_sha256=hashlib.file_digest(open(args.inputs,'rb'),'sha256').hexdigest(),
                 manifest_verified_files=verified_files,input_manifest_present=input_manifest is not None,
                 protocol='Historical matrix: Gaussian each_gain→H5(float32)→mean; Poisson consensus→gain including lambda10',
                 p10_note='Historical parity uses g=1.05; recommended lambda10 policy is consensus without gain; both scores exposed',
                 source_utils_sha256=hashlib.sha256((paper/'papers/ZS-HPD/upstream/utils.py').read_bytes()).hexdigest(),
                 notes_matrix=notes_matrix,per_image_max_error=maxima,finished_at=time.time(),webp=WEBP,
                 evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 matrix=matrix,audit=audit,rows=rows)
    publish(output/'summary.json',summary)
    progress('completed')
    print('COMPLETED',len(rows),'images/conditions',flush=True)

if __name__=='__main__':main()
