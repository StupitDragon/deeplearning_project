"""把三个创新尝试做“最大可组合”的配对评测。

约束：
  * X：高斯 σ=50，K=3 同噪声共识 + g=1.05 高频增益；
  * H5：只适用于裁幅高斯，接在 X 的输出之后；
  * 泊松拆分：只适用于泊松计数，不能和 H5 同时套。

因此得到两条可执行的组合：
  A. 高斯 σ=50：X（共识+增益）→ H5；
  B. 泊松 λ=50：泊松拆分 → X 的高频增益。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))

import utils as up_utils  # noqa: E402
from run_consensus_full import GAIN, gauss_hp, load_np, psnr  # noqa: E402

X_RUNS = [PAPER / "reports" / "_consensus_s50" / f"r{s}" for s in (1234, 2345, 3456)]
POISSON = ROOT / "members" / "pkg_poisson" / "preds_lam50"
OUT = Path(__file__).resolve().parent


def clipped_mean(signal, sigma):
    lo, hi = -signal / sigma, (1 - signal) / sigma
    cdf = np.vectorize(lambda x: (1 + math.erf(x / math.sqrt(2))) / 2, otypes=[np.float64])
    phi = lambda x: np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return signal * (cdf(hi) - cdf(lo)) + sigma * (phi(lo) - phi(hi)) + 1 - cdf(hi)


AXIS = np.linspace(0, 1, 4097)
OBSERVED = clipped_mean(AXIS, 50 / 255)


def h5(pred):
    return np.clip(np.interp(pred, OBSERVED, AXIS), 0, 1).astype(np.float32)


def ssim(a, b):
    ta = torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(0)
    tb = torch.from_numpy(np.ascontiguousarray(b)).float().unsqueeze(0)
    return float(up_utils.ssim_torch(ta, tb))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gaussian_combo():
    rows = []
    for path in sorted((X_RUNS[0] / "outputs" / "denoised").glob("*.png")):
        name = path.name
        gt = load_np(X_RUNS[0] / "outputs" / "clean" / name)
        outs = [load_np(run / "outputs" / "denoised" / name) for run in X_RUNS]
        noisy_hash = [digest(run / "outputs" / "noisy" / name) for run in X_RUNS]
        if len(set(noisy_hash)) != 1:
            raise RuntimeError(f"{name} 的 3 个 run 不是同一张噪声图")

        single = [psnr(gt, out) for out in outs]
        single_ssim = [ssim(gt, out) for out in outs]
        cons = np.mean(outs, axis=0)
        cons_gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        x_h5 = h5(cons_gain)
        h5_cons = h5(cons)
        x_h5_before_gain = np.clip(h5_cons + (GAIN - 1) * gauss_hp(h5_cons), 0, 1)
        h5_each = np.mean([h5(out) for out in outs], axis=0)
        x_each_h5_gain = np.clip(h5_each + (GAIN - 1) * gauss_hp(h5_each), 0, 1)
        gain_each_h5 = np.mean(
            [h5(np.clip(out + (GAIN - 1) * gauss_hp(out), 0, 1)) for out in outs], axis=0
        )
        h5_single = h5(outs[0])
        rows.append(
            {
                "image": Path(name).stem,
                "baseline_psnr": float(np.mean(single)),
                "baseline_ssim": float(np.mean(single_ssim)),
                "x_cons_psnr": psnr(gt, cons),
                "x_cons_gain_psnr": psnr(gt, cons_gain),
                "x_h5_psnr": psnr(gt, x_h5),
                "x_h5_before_gain_psnr": psnr(gt, x_h5_before_gain),
                "x_each_h5_gain_psnr": psnr(gt, x_each_h5_gain),
                "x_each_gain_h5_psnr": psnr(gt, gain_each_h5),
                "h5_single_psnr": psnr(gt, h5_single),
                "x_h5_ssim": ssim(gt, x_h5),
                "x_best_ssim": ssim(gt, gain_each_h5),
                "delta_x": psnr(gt, cons_gain) - float(np.mean(single)),
                "delta_h5_after_x": psnr(gt, x_h5) - psnr(gt, cons_gain),
                "delta_total": psnr(gt, x_h5) - float(np.mean(single)),
                "delta_best": psnr(gt, gain_each_h5) - float(np.mean(single)),
                "delta_h5_alone": psnr(gt, h5_single) - psnr(gt, outs[0]),
            }
        )
    with (OUT / "per_image_gaussian.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    return {
        "images": len(rows),
        "baseline_psnr": mean("baseline_psnr"),
        "baseline_ssim": mean("baseline_ssim"),
        "x_cons_psnr": mean("x_cons_psnr"),
        "x_cons_gain_psnr": mean("x_cons_gain_psnr"),
        "x_h5_psnr": mean("x_h5_psnr"),
        "x_h5_ssim": mean("x_h5_ssim"),
        "x_best_psnr": float(np.mean([r["x_each_gain_h5_psnr"] for r in rows])),
        "x_best_ssim": mean("x_best_ssim"),
        "delta_x": mean("delta_x"),
        "delta_h5_after_x": mean("delta_h5_after_x"),
        "delta_total": mean("delta_total"),
        "delta_best": mean("delta_best"),
        "delta_h5_alone": mean("delta_h5_alone"),
        "wins_total": sum(1 for r in rows if r["delta_total"] > 0),
        "wins_best": sum(1 for r in rows if r["delta_best"] > 0),
        "min_total": min(r["delta_total"] for r in rows),
        "max_total": max(r["delta_total"] for r in rows),
        "orders": {
            "A_cons_gain_h5": float(np.mean([r["x_h5_psnr"] - r["baseline_psnr"] for r in rows])),
            "B_cons_h5_gain": float(np.mean([r["x_h5_before_gain_psnr"] - r["baseline_psnr"] for r in rows])),
            "C_each_h5_mean_gain": float(np.mean([r["x_each_h5_gain_psnr"] - r["baseline_psnr"] for r in rows])),
            "D_each_gain_h5": mean("delta_best"),
        },
        "rows": rows,
    }


def poisson_combo():
    rows = []
    for path in sorted(POISSON.glob("*_s0_pois_split_pred.npy")):
        stem = path.name.replace("_s0_pois_split_pred.npy", "")
        gt = np.load(POISSON / f"{stem}_s0_pois_split_gt.npy").squeeze()
        orig, split = [], []
        for seed in (0, 1, 2):
            orig.append(np.load(POISSON / f"{stem}_s{seed}_orig_pred.npy").squeeze())
            split.append(np.load(POISSON / f"{stem}_s{seed}_pois_split_pred.npy").squeeze())
        orig = [np.clip(x, 0, 1) for x in orig]
        split = [np.clip(x, 0, 1) for x in split]
        split_gain = [np.clip(x + (GAIN - 1) * gauss_hp(x), 0, 1) for x in split]
        cons = np.mean(split, axis=0)
        cons_gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        rows.append(
            {
                "image": stem,
                "baseline_psnr": float(np.mean([psnr(gt, x) for x in orig])),
                "baseline_ssim": float(np.mean([ssim(gt, x) for x in orig])),
                "split_psnr": float(np.mean([psnr(gt, x) for x in split])),
                "split_gain_psnr": float(np.mean([psnr(gt, x) for x in split_gain])),
                "split_cons_gain_psnr": psnr(gt, cons_gain),
                "split_ssim": float(np.mean([ssim(gt, x) for x in split])),
                "split_gain_ssim": float(np.mean([ssim(gt, x) for x in split_gain])),
                "split_cons_gain_ssim": ssim(gt, cons_gain),
                "delta_split": float(np.mean([psnr(gt, x) for x in split])) - float(np.mean([psnr(gt, x) for x in orig])),
                "delta_gain": float(np.mean([psnr(gt, x) for x in split_gain])) - float(np.mean([psnr(gt, x) for x in split])),
                "delta_total": float(np.mean([psnr(gt, x) for x in split_gain])) - float(np.mean([psnr(gt, x) for x in orig])),
            }
        )
    with (OUT / "per_image_poisson.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    return {
        "images": len(rows),
        "baseline_psnr": mean("baseline_psnr"),
        "baseline_ssim": mean("baseline_ssim"),
        "split_psnr": mean("split_psnr"),
        "split_gain_psnr": mean("split_gain_psnr"),
        "split_cons_gain_psnr": mean("split_cons_gain_psnr"),
        "split_ssim": mean("split_ssim"),
        "split_gain_ssim": mean("split_gain_ssim"),
        "split_cons_gain_ssim": mean("split_cons_gain_ssim"),
        "delta_split": mean("delta_split"),
        "delta_gain": mean("delta_gain"),
        "delta_total": mean("delta_total"),
        "wins_total": sum(1 for r in rows if r["delta_total"] > 0),
        "wins_gain": sum(1 for r in rows if r["delta_gain"] > 0),
        "min_total": min(r["delta_total"] for r in rows),
        "max_total": max(r["delta_total"] for r in rows),
        "rows": rows,
    }


def main():
    g = gaussian_combo()
    p = poisson_combo()
    summary = {
        "gaussian_s50": g,
        "poisson_l50": p,
        "note": "H5 只对裁幅高斯，泊松拆分只对泊松计数；三者不能同时套在同一个噪声模型上。poisson_l50 是单次拆分+增益的后处理口径；poisson_sameinput_consensus 是固定同噪声图的新训练 K=3 口径。",
    }
    cons_path = OUT / "summary_poisson_consensus.json"
    if cons_path.exists():
        pc = json.loads(cons_path.read_text(encoding="utf-8"))
        summary["poisson_sameinput_consensus"] = {
            k: v for k, v in pc.items() if k != "rows"
        }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("=== Gaussian sigma=50 ===")
    for k in ("baseline_psnr", "x_cons_gain_psnr", "x_h5_psnr", "x_best_psnr", "delta_x", "delta_h5_after_x", "delta_total", "delta_best", "delta_h5_alone", "wins_total", "wins_best", "x_best_ssim"):
        print(f"{k}: {g[k]}")
    print("orders:", g["orders"])
    print("=== Poisson lambda=50 ===")
    for k in ("baseline_psnr", "split_psnr", "split_gain_psnr", "split_cons_gain_psnr", "delta_split", "delta_gain", "delta_total", "wins_total", "wins_gain", "split_gain_ssim"):
        print(f"{k}: {p[k]}")


if __name__ == "__main__":
    main()
