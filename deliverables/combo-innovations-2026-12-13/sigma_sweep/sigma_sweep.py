"""H5 的噪声强度扫描：σ=10/25/50 下的 X+H5 组合。

数据复用 X 的三档同图 3-run 输出，不重新训练。
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_combo import clipped_mean, gauss_hp, load_np, psnr, ssim  # noqa: E402

GAIN = 1.05
HERE = Path(__file__).resolve().parent
AXIS = np.linspace(0, 1, 4097)
LUT = {
    10: clipped_mean(AXIS, 10 / 255),
    25: clipped_mean(AXIS, 25 / 255),
    50: clipped_mean(AXIS, 50 / 255),
}
RUNS = {
    10: [PAPER / "reports" / "_consensus_s10" / f"r{s}" for s in (1234, 2345, 3456)],
    25: [PAPER / "reports" / "_consensus_full" / f"r{s}" for s in (1234, 2345, 3456)],
    50: [PAPER / "reports" / "_consensus_s50" / f"r{s}" for s in (1234, 2345, 3456)],
}


def h5(pred, sigma):
    return np.clip(np.interp(pred, LUT[sigma], AXIS), 0, 1).astype(np.float32)


def run_sigma(sigma):
    rows = []
    runs = RUNS[sigma]
    for path in sorted((runs[0] / "outputs" / "denoised").glob("*.png")):
        name = path.name
        gt = load_np(runs[0] / "outputs" / "clean" / name)
        outs = [load_np(run / "outputs" / "denoised" / name) for run in runs]
        single = [psnr(gt, out) for out in outs]
        single_ssim = [ssim(gt, out) for out in outs]
        cons = np.mean(outs, axis=0)
        gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        x_h5 = np.mean(
            [h5(np.clip(out + (GAIN - 1) * gauss_hp(out), 0, 1), sigma) for out in outs],
            axis=0,
        )
        h5_alone = h5(outs[0], sigma)
        rows.append(
            {
                "image": path.stem,
                "baseline_psnr": float(np.mean(single)),
                "baseline_ssim": float(np.mean(single_ssim)),
                "x_psnr": psnr(gt, gain),
                "x_ssim": ssim(gt, gain),
                "x_h5_psnr": psnr(gt, x_h5),
                "x_h5_ssim": ssim(gt, x_h5),
                "h5_alone_psnr": psnr(gt, h5_alone),
                "h5_alone_ssim": ssim(gt, h5_alone),
                "delta_x": psnr(gt, gain) - float(np.mean(single)),
                "delta_h5_after_x": psnr(gt, x_h5) - psnr(gt, gain),
                "delta_total": psnr(gt, x_h5) - float(np.mean(single)),
                "delta_h5_alone": psnr(gt, h5_alone) - single[0],
            }
        )
    with (HERE / f"per_image_sigma{sigma}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    deltas = np.array([r["delta_total"] for r in rows])
    rng = np.random.default_rng(20261213 + sigma)
    boot = np.array([rng.choice(deltas, len(deltas), replace=True).mean() for _ in range(20000)])
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    worst = max(rows, key=lambda r: r["delta_total"])
    return {
        "sigma": sigma,
        "images": len(rows),
        "baseline_psnr": mean("baseline_psnr"),
        "baseline_ssim": mean("baseline_ssim"),
        "x_psnr": mean("x_psnr"),
        "x_ssim": mean("x_ssim"),
        "x_h5_psnr": mean("x_h5_psnr"),
        "x_h5_ssim": mean("x_h5_ssim"),
        "h5_alone_psnr": mean("h5_alone_psnr"),
        "h5_alone_ssim": mean("h5_alone_ssim"),
        "delta_x": mean("delta_x"),
        "delta_h5_after_x": mean("delta_h5_after_x"),
        "delta_total": mean("delta_total"),
        "delta_h5_alone": mean("delta_h5_alone"),
        "median_total": float(np.median(deltas)),
        "wins": int((deltas > 0).sum()),
        "min_total": float(deltas.min()),
        "max_total": float(deltas.max()),
        "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "mean_without_worst": float(
            np.mean([r["delta_total"] for r in rows if r["image"] != worst["image"]])
        ),
        "worst_image": worst["image"],
        "worst_delta": worst["delta_total"],
        "rows": rows,
    }


def main():
    results = [run_sigma(s) for s in (10, 25, 50)]
    summary = {"sigmas": results}
    (HERE / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (HERE / "sigma_curve.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "delta_x", "delta_h5_after_x", "delta_total", "delta_h5_alone"])
        for r in results:
            w.writerow([r["sigma"], r["delta_x"], r["delta_h5_after_x"], r["delta_total"], r["delta_h5_alone"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    xs = [r["sigma"] for r in results]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    ax.axhline(0, color="#666", lw=0.8, ls="--")
    ax.plot(xs, [r["delta_x"] for r in results], "o-", color="#2f6fed", lw=2, label="X (consensus + gain)")
    ax.plot(xs, [r["delta_total"] for r in results], "o-", color="#b45309", lw=2, label="X + H5")
    ax.plot(xs, [r["delta_h5_alone"] for r in results], "o--", color="#6b7280", lw=1.5, label="H5 alone")
    for r in results:
        ax.annotate(f'{r["delta_total"]:+.3f}', (r["sigma"], r["delta_total"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#b45309")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Gaussian noise σ")
    ax.set_ylabel("ΔPSNR vs single-run baseline (dB)")
    ax.set_title("H5 clipping correction across noise levels (Kodak24, 3 runs)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "sigma_curve.png")
    print(json.dumps({r["sigma"]: {
        "x": round(r["delta_x"], 4),
        "x_h5": round(r["delta_total"], 4),
        "h5_alone": round(r["delta_h5_alone"], 4),
        "median": round(r["median_total"], 4),
        "wins": r["wins"],
        "ci": [round(r["ci"][0], 4), round(r["ci"][1], 4)],
    } for r in results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
