"""补跑泊松 λ=25/10 的同图 K=3 预测。

λ=25：包内没有预测，补 orig seed0 + split seed0/1/2。
λ=10：包内有 seed0 预测，只补 split seed1/2。
噪声固定为同一个 seed0 realization；只变初始化、像素库和训练随机流。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import center_crop, to_tensor

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))

import tools  # noqa: E402
from model import dual_band_freq_loss, network, zsn2n_cross_loss  # noqa: E402
from utils import add_noise  # noqa: E402

DATA = PAPER / "datasets" / "kodak24"
HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE.parent / "run"
P = 0.5
MG = 8
SG = 15
STEPS = 1500


def seed_all(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s & 0xFFFFFFFF)


@torch.no_grad()
def infer(net, y):
    return (y - net(y)).clamp(0, 1)


def train(lam, sd, i, gt, y, K, ds, arm, bank):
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


def run_lam(lam, limit, runs_filter):
    out = RUN_ROOT / f"lam{lam}_sameinput"
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(
            {"noise": "poisson", "lambda": lam, "noise_seed": "fixed to seed 0",
             "purpose": "same-input K=3 consensus for lambda sweep", "steps": STEPS},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"=== lambda {lam} ===", flush=True)
    for i in range(1, limit + 1):
        name = f"kodim{i:02d}"
        gt = center_crop(
            to_tensor(Image.open(DATA / f"{name}.png").convert("RGB")), [256, 256]
        ).unsqueeze(0).cuda()
        seed_all(5000 * 0 + i)
        y = add_noise(gt, "poisson", lam)
        K = (y * lam).round()
        np.save(out / "meta" / f"{name}_gt.npy", gt.cpu().numpy().astype("float32"))
        np.save(out / "meta" / f"{name}_noisy.npy", y.cpu().numpy().astype("float32"))
        ds = tools.content_aware_downsample_larger_region(y)

        for sd in (0, 1, 2):
            if sd not in runs_filter:
                continue
            arms = ["pois_split"]
            if lam == 25 and sd == 0:
                arms = ["orig", "pois_split"]
            # λ=10 的 seed0 已有包内预测，runs_filter 会把它排除。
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
                pred, sec = train(lam, sd, i, gt, y, K, ds, arm, bank)
                np.save(dest, pred.detach().cpu().numpy().astype("float32"))
                print(f"{name} s{sd} {arm} done {sec:.1f}s", flush=True)
                del pred, bank
                torch.cuda.empty_cache()
        del gt, y, K, ds
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="25,10")
    ap.add_argument("--limit", type=int, default=24)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    for lam in [int(x) for x in args.lams.split(",")]:
        if lam == 25:
            runs = {0, 1, 2}
        elif lam == 10:
            runs = {1, 2}
        else:
            raise ValueError("只支持 λ=25/10")
        run_lam(lam, args.limit, runs)


if __name__ == "__main__":
    main()
