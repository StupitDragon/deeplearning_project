"""Poisson count-splitting supervision vs the original spatial bank pair.

Official Poisson generation (verified):  y = Poisson(lambda * x) / lambda   =>  K = round(y*lambda) are integer counts.

Split (GR2R-style, same coordinate, no spatial matching):
    K1 ~ Binomial(K, p),  K2 = K - K1
    y1 = K1/(lambda*p),   y2 = K2/(lambda*(1-p))
Given the true intensity, K1 and K2 are independent, and both are unbiased for x.
Verified on kodim01 lambda=25: noise var 0.0336 vs theory 0.0335; corr(noise1,noise2) = -0.00015.

Arms
  orig       : local downsampled cross loss + spectral on spatial bank pair  (baseline)
  pois_split : local downsampled cross loss + spectral on (y1,y2) Poisson split
Both share the same noisy input, the same downsample, the same init seed and training seed.
Inference: plain, y - net(y) with y = K/lambda (the original observed image).
"""
import json, time, argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, center_crop
import tools
from model import network, zsn2n_cross_loss, dual_band_freq_loss
from utils import add_noise, ssim_torch

LAM = 25
P = 0.5
MG = 8          # official config: Poisson uses config defaults (M=8, patch=9, sigma=15)
SG = 15


def seed_all(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s & 0xFFFFFFFF)


def psnr(a, b):
    return -10 * torch.log10((a - b).square().mean()).item()


@torch.no_grad()
def infer(net, y):
    return (y - net(y)).clamp(0, 1)


ap = argparse.ArgumentParser()
ap.add_argument('--lam', type=int, default=LAM)
ap.add_argument('--seeds', default='0')
ap.add_argument('--arms', default='orig,pois_split')
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--out', default='poisson_split')
ap.add_argument('--save', action='store_true')
args = ap.parse_args()
Path(args.out).mkdir(exist_ok=True)
rows = []

for sd in [int(v) for v in args.seeds.split(',')]:
    for i in range(1, 25):
        name = f'kodim{i:02d}'
        seed_all(5000 * sd + i)
        gt = center_crop(to_tensor(Image.open(f'data/{name}.png').convert('RGB')), [256, 256]).unsqueeze(0).cuda()
        y = add_noise(gt, 'poisson', args.lam)          # y = K/lambda
        K = (y * args.lam).round()
        ds = tools.content_aware_downsample_larger_region(y)
        seed_all(6000 + 5000 * sd + i)
        with torch.no_grad():
            bank = tools.build_random_blank(y, patch_size=9, M=MG, num_random_candidates_per_anchor=1024,
                                            similarity_metric='l1', anchor_processing_batch_size=512,
                                            sigma=SG, device=y.device)
        for arm in args.arms.split(','):
            t_io = 0.0
            seed_all(7000 * sd + i)
            net = network(3).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            sch = torch.optim.lr_scheduler.MultiStepLR(opt, [500, 1000], gamma=0.5)
            seed_all(7000 * sd + i + 99991)
            t0 = time.perf_counter(); t_steady = 0.0
            for st in range(args.steps):
                net.train()
                d1 = ds[0] if st % 2 == 0 else ds[2]
                d2 = ds[1] if st % 2 == 0 else ds[3]
                ts = time.perf_counter()
                if arm == 'orig':
                    a, b = tools.random_noisy(y, bank, M=MG)
                    n_hat = net(a)
                    loss = zsn2n_cross_loss(net, d1, d2) + dual_band_freq_loss(a - n_hat, b)
                else:
                    K1 = torch.binomial(K, torch.full_like(K, P))
                    K2 = K - K1
                    y1 = K1 / (args.lam * P)
                    y2 = K2 / (args.lam * (1 - P))
                    n_hat = net(y1)
                    loss = zsn2n_cross_loss(net, d1, d2) + dual_band_freq_loss(y1 - n_hat, y2)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                if st >= 500:
                    t_steady += time.perf_counter() - ts
            torch.cuda.synchronize()
            t_train = time.perf_counter() - t0
            net.eval()
            t1 = time.perf_counter(); pred = infer(net, y); torch.cuda.synchronize()
            t_inf = time.perf_counter() - t1
            rec = {'image': name, 'seed': sd, 'arm': arm, 'lam': args.lam,
                   'train_sec': t_train, 'steady_sec': t_steady, 'infer_sec': t_inf,
                   'psnr': psnr(pred, gt), 'ssim': ssim_torch(gt, pred).item(),
                   'mse': (pred - gt).square().mean().item(), 'noisy_psnr': psnr(y, gt)}
            if args.save:
                import os
                os.makedirs(Path(args.out)/'preds', exist_ok=True)
                tag=f"{name}_s{sd}_{arm}"
                np.save(Path(args.out)/'preds'/f"{tag}_pred.npy", pred.detach().cpu().numpy().astype('float32'))
                np.save(Path(args.out)/'preds'/f"{tag}_gt.npy", gt.detach().cpu().numpy().astype('float32'))
                np.save(Path(args.out)/'preds'/f"{tag}_noisy.npy", y.detach().cpu().numpy().astype('float32'))
                torch.save(net.state_dict(), Path(args.out)/'preds'/f"{tag}_w.pt")
            rows.append(rec)
            print('PSPLIT', name, sd, f"{arm:11s}", f"psnr={rec['psnr']:.4f}", f"ssim={rec['ssim']:.5f}",
                  f"train={t_train:.1f}s", flush=True)
            del net, opt, sch, pred; torch.cuda.empty_cache()
        del gt, y, K, ds, bank; torch.cuda.empty_cache()

import statistics as st
print()
for arm in args.arms.split(','):
    rr = [r for r in rows if r['arm'] == arm]
    print(f"SUMMARY {arm:11s} PSNR={st.mean([r['psnr'] for r in rr]):.4f} "
          f"SSIM={st.mean([r['ssim'] for r in rr]):.5f} "
          f"train={st.mean([r['train_sec'] for r in rr]):.1f}s "
          f"steady={st.mean([r['steady_sec'] for r in rr]):.1f}s", flush=True)
arms = args.arms.split(',')
if 'orig' in arms and 'pois_split' in arms:
    o = {r['image']: r for r in rows if r['arm'] == 'orig'}
    g = {r['image']: r for r in rows if r['arm'] == 'pois_split'}
    d = [g[i]['psnr'] - o[i]['psnr'] for i in sorted(o)]
    n = len(d); m = st.mean(d); se = st.stdev(d) / n ** 0.5
    red = [1 - g[i]['mse'] / o[i]['mse'] for i in sorted(o)]
    print(f"PAIRED pois_split-orig dPSNR={m:+.4f} CI95=[{m-1.96*se:+.4f},{m+1.96*se:+.4f}] "
          f"wins={sum(1 for x in d if x>0)}/{n} degraded={sum(1 for x in d if x<0)}/{n} "
          f"rawMSE_reduction={st.mean(red)*100:+.2f}%", flush=True)
json.dump(rows, open(Path(args.out) / 'results.json', 'w'), indent=1)
print('DONE', flush=True)
