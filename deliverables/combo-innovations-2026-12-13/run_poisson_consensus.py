"""泊松 λ=50：固定同一张噪声图，训练 3 次，供 X 的同图共识使用。

与 pkg_poisson/run_poisson_split.py 的唯一区别：
  * 噪声种子固定为 seed 0 的 realization；
  * 只改模型初始化、像素库采样流和训练随机流（sd=0/1/2）。
这样 3 个输出才满足 X 的“同一 noisy 图、独立训练”前提。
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

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))

import tools  # noqa: E402
from model import dual_band_freq_loss, network, zsn2n_cross_loss  # noqa: E402
from utils import add_noise  # noqa: E402

DATA = PAPER / "datasets" / "kodak24"
OUT = Path(__file__).resolve().parent / "run" / "lam50_sameinput"
LAM = 50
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=24, help="只跑前 N 张，用于 smoke test")
    ap.add_argument("--runs", default="0,1,2")
    args = ap.parse_args()
    runs = [int(x) for x in args.runs.split(",")]
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(
        json.dumps(
            {
                "noise": "poisson",
                "lambda": LAM,
                "noise_seed": "fixed to seed 0 realization",
                "runs": [0, 1, 2],
                "steps": STEPS,
                "p": P,
                "M": MG,
                "sigma_g": SG,
                "purpose": "same-input K=3 consensus for X + Poisson split",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    for i in range(1, args.limit + 1):
        name = f"kodim{i:02d}"
        gt = center_crop(
            to_tensor(Image.open(DATA / f"{name}.png").convert("RGB")), [256, 256]
        ).unsqueeze(0).cuda()
        # 固定噪声：与包内 seed 0 完全同一 realization。
        seed_all(5000 * 0 + i)
        y = add_noise(gt, "poisson", LAM)
        K = (y * LAM).round()
        np.save(OUT / "meta" / f"{name}_gt.npy", gt.cpu().numpy().astype("float32"))
        np.save(OUT / "meta" / f"{name}_noisy.npy", y.cpu().numpy().astype("float32"))
        ds = tools.content_aware_downsample_larger_region(y)

        for sd in runs:
            dest = OUT / f"{name}_s{sd}_pois_split_pred.npy"
            if dest.exists():
                print(f"skip {name} run{sd}", flush=True)
                continue
            # 只改像素库采样流；噪声 y/K 固定不变。
            seed_all(6000 + 5000 * sd + i)
            with torch.no_grad():
                bank = tools.build_random_blank(
                    y,
                    patch_size=9,
                    M=MG,
                    num_random_candidates_per_anchor=1024,
                    similarity_metric="l1",
                    anchor_processing_batch_size=512,
                    sigma=SG,
                    device=y.device,
                )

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
                K1 = torch.binomial(K, torch.full_like(K, P))
                K2 = K - K1
                y1 = K1 / (LAM * P)
                y2 = K2 / (LAM * (1 - P))
                n_hat = net(y1)
                loss = zsn2n_cross_loss(net, d1, d2) + dual_band_freq_loss(y1 - n_hat, y2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            torch.cuda.synchronize()
            net.eval()
            pred = infer(net, y)
            np.save(dest, pred.detach().cpu().numpy().astype("float32"))
            print(
                f"{name} run{sd} done {time.perf_counter()-t0:.1f}s "
                f"pred={dest.name}",
                flush=True,
            )
            del net, opt, sch, pred, bank
            torch.cuda.empty_cache()
        del gt, y, K, ds
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
