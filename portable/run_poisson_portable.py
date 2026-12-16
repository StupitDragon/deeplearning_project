"""在便携包里跑泊松同图 K=3：从固定 meta 读 gt/noisy，不重新生成噪声。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
PAPER = CODE / "papers" / "ZS-HPD"
DATA = ROOT / "data" / "kodak24"
NOISE = ROOT / "noise" / "poisson"
OUT = ROOT / "runs" / "poisson"
sys.path.insert(0, str(PAPER / "upstream"))

import tools  # noqa: E402
from model import dual_band_freq_loss, network, zsn2n_cross_loss  # noqa: E402

P = 0.5
MG = 8
SG = 15
STEPS = 1500


def seed_all(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s & 0xFFFFFFFF)


def tensor(a):
    t = torch.from_numpy(np.asarray(a, dtype=np.float32))
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t.cuda()


@torch.no_grad()
def infer(net, y):
    return (y - net(y)).clamp(0, 1)


def psnr(a, b):
    return -10 * torch.log10((a - b).square().mean()).item()


def train(lam, sd, i, y, K, ds, arm, bank):
    seed_all(7000 * sd + i)
    net = network(3).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [500, 1000], gamma=0.5)
    seed_all(7000 * sd + i + 99991)
    t0 = time.perf_counter()
    for st in range(STEPS):
        net.train()
        d1 = ds[0] if st % 2 == 0 else ds[2]
        d2 = ds[1] if st % 2 == 0 else ds[3]
        if arm == "orig":
            a, b = tools.random_noisy(y, bank, M=MG)
            n_hat = net(a)
            loss = zsn2n_cross_loss(net, d1, d2) + dual_band_freq_loss(a - n_hat, b)
        else:
            K1 = torch.binomial(K, torch.full_like(K, P))
            K2 = K - K1
            y1 = K1 / (lam * P)
            y2 = K2 / (lam * (1 - P))
            n_hat = net(y1)
            loss = zsn2n_cross_loss(net, d1, d2) + dual_band_freq_loss(y1 - n_hat, y2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    torch.cuda.synchronize()
    net.eval()
    pred = infer(net, y)
    del net, opt, sch
    torch.cuda.empty_cache()
    return pred, time.perf_counter() - t0


def run_lam(lam, limit, runs, with_orig):
    out = OUT / f"lam{lam}"
    out.mkdir(parents=True, exist_ok=True)
    meta = NOISE / f"lam{lam}" / "meta"
    print(f"=== lambda {lam} ===", flush=True)
    for i in range(1, limit + 1):
        name = f"kodim{i:02d}"
        gt = tensor(np.load(meta / f"{name}_gt.npy"))
        y = tensor(np.load(meta / f"{name}_noisy.npy"))
        K = (y * lam).round()
        ds = tools.content_aware_downsample_larger_region(y)
        for sd in runs:
            arms = ["pois_split"] + (["orig"] if (sd == 0 and with_orig) else [])
            for arm in arms:
                dest = out / f"{name}_s{sd}_{arm}_pred.npy"
                if dest.exists():
                    print(f"skip {name} s{sd} {arm}", flush=True)
                    continue
                seed_all(6000 + 5000 * sd + i)
                with torch.no_grad():
                    bank = tools.build_random_blank(
                        y, patch_size=9, M=MG, num_random_candidates_per_anchor=1024,
                        similarity_metric="l1", anchor_processing_batch_size=512,
                        sigma=SG, device=y.device,
                    )
                pred, sec = train(lam, sd, i, y, K, ds, arm, bank)
                np.save(dest, pred.detach().cpu().numpy().astype("float32"))
                print(f"{name} s{sd} {arm} done {sec:.1f}s psnr={psnr(gt, pred):.4f}", flush=True)
                del pred, bank
                torch.cuda.empty_cache()
        del gt, y, K, ds
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="50,25,10")
    ap.add_argument("--runs", default="0,1,2")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--no-orig", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    for lam in [int(x) for x in args.lams.split(",")]:
        run_lam(lam, args.limit, [int(x) for x in args.runs.split(",")], not args.no_orig)


if __name__ == "__main__":
    main()
