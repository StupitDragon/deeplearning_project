"""评估泊松 λ=50 的同图 K=3 共识 + 高频增益。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))

import utils as up_utils  # noqa: E402
from run_consensus_full import GAIN, gauss_hp, psnr  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE / "run" / "lam50_sameinput"
REF = ROOT / "members" / "pkg_poisson" / "preds_lam50"


def ssim(a, b):
    ta = torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(0)
    tb = torch.from_numpy(np.ascontiguousarray(b)).float().unsqueeze(0)
    return float(up_utils.ssim_torch(ta, tb))


def main():
    rows = []
    for gt_path in sorted((RUN / "meta").glob("*_gt.npy")):
        name = gt_path.name.replace("_gt.npy", "")
        gt = np.load(gt_path).squeeze()
        noisy = np.load(RUN / "meta" / f"{name}_noisy.npy").squeeze()
        preds = [
            np.load(RUN / f"{name}_s{sd}_pois_split_pred.npy").squeeze()
            for sd in (0, 1, 2)
        ]
        single_new = [psnr(gt, p) for p in preds]
        single_new_mean = float(np.mean(single_new))
        cons = np.mean(preds, axis=0)
        cons_gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)

        # 同一张噪声图上的既有 seed 0 基线/单次拆分
        orig0 = np.clip(np.load(REF / f"{name}_s0_orig_pred.npy").squeeze(), 0, 1)
        split0 = np.clip(np.load(REF / f"{name}_s0_pois_split_pred.npy").squeeze(), 0, 1)
        rows.append(
            {
                "image": name,
                "orig0_psnr": psnr(gt, orig0),
                "split0_psnr": psnr(gt, split0),
                "cons_psnr": psnr(gt, cons),
                "cons_gain_psnr": psnr(gt, cons_gain),
                "single_new_mean_psnr": single_new_mean,
                "orig0_ssim": ssim(gt, orig0),
                "split0_ssim": ssim(gt, split0),
                "cons_gain_ssim": ssim(gt, cons_gain),
                "delta_split0": psnr(gt, split0) - psnr(gt, orig0),
                "delta_cons": psnr(gt, cons) - psnr(gt, orig0),
                "delta_cons_gain": psnr(gt, cons_gain) - psnr(gt, orig0),
                "gain_over_split0": psnr(gt, cons_gain) - psnr(gt, split0),
                "cons_over_new_single": psnr(gt, cons) - single_new_mean,
                "gain_over_new_single": psnr(gt, cons_gain) - single_new_mean,
                "noise_psnr": psnr(gt, noisy),
                # 与包内 seed0 预测做一致性检查
                "run0_vs_pkg_seed0": float(np.max(np.abs(preds[0] - split0))),
            }
        )

    with (HERE / "per_image_poisson_consensus.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    mean = lambda k: float(np.mean([r[k] for r in rows]))
    d = [r["delta_cons_gain"] for r in rows]
    summary = {
        "images": len(rows),
        "baseline_orig0_psnr": mean("orig0_psnr"),
        "baseline_orig0_ssim": mean("orig0_ssim"),
        "split0_psnr": mean("split0_psnr"),
        "split0_ssim": mean("split0_ssim"),
        "cons_psnr": mean("cons_psnr"),
        "cons_gain_psnr": mean("cons_gain_psnr"),
        "single_new_mean_psnr": mean("single_new_mean_psnr"),
        "cons_gain_ssim": mean("cons_gain_ssim"),
        "delta_split0": mean("delta_split0"),
        "delta_cons": mean("delta_cons"),
        "delta_cons_gain": mean("delta_cons_gain"),
        "gain_over_split0": mean("gain_over_split0"),
        "cons_over_new_single": mean("cons_over_new_single"),
        "gain_over_new_single": mean("gain_over_new_single"),
        "wins_over_orig0": sum(1 for r in rows if r["delta_cons_gain"] > 0),
        "wins_gain_over_split0": sum(1 for r in rows if r["gain_over_split0"] > 0),
        "min_delta": min(d),
        "max_delta": max(d),
        "median_delta": float(np.median(d)),
        "mean_without_kodim18": float(np.mean([r["delta_cons_gain"] for r in rows if r["image"] != "kodim18"])),
        "max_run0_vs_pkg_seed0": max(r["run0_vs_pkg_seed0"] for r in rows),
        "rows": rows,
    }
    (HERE / "summary_poisson_consensus.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
