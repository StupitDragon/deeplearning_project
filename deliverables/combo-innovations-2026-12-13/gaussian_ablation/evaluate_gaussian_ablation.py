"""高斯 σ=50 的统一消融：K=1/2/3/5、g 扫描、H5 全 24 图。

5 个 run：r1234/r2345/r3456（原 3 run）+ r4567/r5678（补的 2 run）。
K 曲线取前 K 个 run；所有 run 共用同一张噪声图。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_combo import GAIN, gauss_hp, h5, load_np, psnr, ssim  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = [
    PAPER / "reports" / "_consensus_s50" / f"r{s}" for s in (1234, 2345, 3456)
] + [
    PAPER / "reports" / "_consensus_s50_ext" / f"r{s}" for s in (4567, 5678)
]
KS = (1, 2, 3, 5)
GS = (1.00, 1.02, 1.05, 1.08)


def stats(vals):
    vals = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(20261214 + len(vals))
    boot = np.array([rng.choice(vals, len(vals), replace=True).mean() for _ in range(20000)])
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "wins": int((vals > 0).sum()),
        "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def main():
    rows = []
    g_rows = []
    for path in sorted((RUNS[0] / "outputs" / "denoised").glob("*.png")):
        name = path.name
        gt = load_np(RUNS[0] / "outputs" / "clean" / name)
        outs = [load_np(run / "outputs" / "denoised" / name) for run in RUNS]
        single = [psnr(gt, o) for o in outs]
        single_ssim = [ssim(gt, o) for o in outs]
        baseline5 = float(np.mean(single))
        baseline3 = float(np.mean(single[:3]))
        h5_alone = h5(outs[0])
        h5_delta = psnr(gt, h5_alone) - single[0]
        row = {
            "image": path.stem,
            "baseline3_psnr": baseline3,
            "baseline5_psnr": baseline5,
            "baseline5_ssim": float(np.mean(single_ssim)),
            "h5_alone_psnr": psnr(gt, h5_alone),
            "delta_h5_alone": h5_delta,
        }
        for K in KS:
            cons = np.mean(outs[:K], axis=0)
            gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
            h5_each = np.mean(
                [h5(np.clip(o + (GAIN - 1) * gauss_hp(o), 0, 1)) for o in outs[:K]],
                axis=0,
            )
            row[f"K{K}_x_psnr"] = psnr(gt, gain)
            row[f"K{K}_xh5_psnr"] = psnr(gt, h5_each)
            row[f"K{K}_x_delta"] = psnr(gt, gain) - baseline5
            row[f"K{K}_xh5_delta"] = psnr(gt, h5_each) - baseline5
            row[f"K{K}_xh5_ssim"] = ssim(gt, h5_each)
        cons3 = np.mean(outs[:3], axis=0)
        for g in GS:
            x = np.clip(cons3 + (g - 1) * gauss_hp(cons3), 0, 1)
            xh5 = np.mean(
                [h5(np.clip(o + (g - 1) * gauss_hp(o), 0, 1)) for o in outs[:3]],
                axis=0,
            )
            g_rows.append(
                {
                    "image": path.stem,
                    "g": g,
                    "x_psnr": psnr(gt, x),
                    "xh5_psnr": psnr(gt, xh5),
                    "x_delta": psnr(gt, x) - baseline5,
                    "xh5_delta": psnr(gt, xh5) - baseline5,
                }
            )
        rows.append(row)

    with (HERE / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    mean = lambda key: float(np.mean([r[key] for r in rows]))
    baseline = mean("baseline5_psnr")
    baseline3 = mean("baseline3_psnr")
    k_curve = []
    for K in KS:
        xd = [r[f"K{K}_x_delta"] for r in rows]
        hd = [r[f"K{K}_xh5_delta"] for r in rows]
        k_curve.append(
            {
                "K": K,
                "x_psnr": mean(f"K{K}_x_psnr"),
                "xh5_psnr": mean(f"K{K}_xh5_psnr"),
                "x_delta": float(np.mean(xd)),
                "xh5_delta": float(np.mean(hd)),
                "x_stats": stats(xd),
                "xh5_stats": stats(hd),
                "xh5_ssim": mean(f"K{K}_xh5_ssim"),
            }
        )

    g_curve = []
    for g in GS:
        rr = [r for r in g_rows if r["g"] == g]
        g_curve.append(
            {
                "g": g,
                "x_delta": float(np.mean([r["x_delta"] for r in rr])),
                "xh5_delta": float(np.mean([r["xh5_delta"] for r in rr])),
                "x_psnr": float(np.mean([r["x_psnr"] for r in rr])),
                "xh5_psnr": float(np.mean([r["xh5_psnr"] for r in rr])),
            }
        )

    holdout = [r for r in rows if int(r["image"].split("kodim")[-1]) >= 7]
    h5_all = [r["delta_h5_alone"] for r in rows]
    h5_hold = [r["delta_h5_alone"] for r in holdout]
    summary = {
        "runs": [str(p) for p in RUNS],
        "baseline3_psnr": baseline3,
        "baseline5_psnr": baseline,
        "h5_alone_all24": {
            "psnr": mean("h5_alone_psnr"),
            "delta": float(np.mean(h5_all)),
            "stats": stats(h5_all),
        },
        "h5_alone_kodak07_24": {
            "delta": float(np.mean(h5_hold)),
            "stats": stats(h5_hold),
        },
        "K_curve": k_curve,
        "g_curve": g_curve,
        "rows": rows,
        "g_rows": g_rows,
    }
    (HERE / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (HERE / "ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["K", "x_psnr", "xh5_psnr", "x_delta", "xh5_delta", "xh5_median", "xh5_wins", "ci_lo", "ci_hi", "xh5_ssim"])
        for r in k_curve:
            s = r["xh5_stats"]
            w.writerow([r["K"], r["x_psnr"], r["xh5_psnr"], r["x_delta"], r["xh5_delta"], s["median"], s["wins"], s["ci"][0], s["ci"][1], r["xh5_ssim"]])
    with (HERE / "g_sweep.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["g", "x_delta", "xh5_delta", "x_psnr", "xh5_psnr"])
        for r in g_curve:
            w.writerow([r["g"], r["x_delta"], r["xh5_delta"], r["x_psnr"], r["xh5_psnr"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160)
    xs = [r["K"] for r in k_curve]
    ax1.axhline(0, color="#666", lw=.8, ls="--")
    ax1.plot(xs, [r["x_delta"] for r in k_curve], "o-", color="#2f6fed", label="X (consensus + gain)")
    ax1.plot(xs, [r["xh5_delta"] for r in k_curve], "o-", color="#b45309", label="X + H5")
    for r in k_curve:
        ax1.annotate(f'{r["xh5_delta"]:+.3f}', (r["K"], r["xh5_delta"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#b45309")
    ax1.set_xticks(xs)
    ax1.set_xlabel("K (independent runs)")
    ax1.set_ylabel("ΔPSNR vs 5-run single baseline (dB)")
    ax1.set_title("Consensus K curve")
    ax1.grid(alpha=.25)
    ax1.legend(frameon=False, fontsize=8)

    gs = [r["g"] for r in g_curve]
    ax2.axhline(0, color="#666", lw=.8, ls="--")
    ax2.plot(gs, [r["x_delta"] for r in g_curve], "o-", color="#2f6fed", label="X only")
    ax2.plot(gs, [r["xh5_delta"] for r in g_curve], "o-", color="#b45309", label="X + H5")
    for r in g_curve:
        ax2.annotate(f'{r["xh5_delta"]:+.3f}', (r["g"], r["xh5_delta"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#b45309")
    ax2.set_xticks(gs)
    ax2.set_xlabel("HF gain g")
    ax2.set_ylabel("ΔPSNR (dB)")
    ax2.set_title("g sweep (K=3)")
    ax2.grid(alpha=.25)
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "gaussian_ablation.png")

    print(json.dumps({
        "baseline5": round(baseline, 4),
        "baseline3": round(baseline3, 4),
        "K": {r["K"]: {"x": round(r["x_delta"], 4), "xh5": round(r["xh5_delta"], 4), "median": round(r["xh5_stats"]["median"], 4), "wins": r["xh5_stats"]["wins"]} for r in k_curve},
        "g": {r["g"]: {"x": round(r["x_delta"], 4), "xh5": round(r["xh5_delta"], 4)} for r in g_curve},
        "h5_all24": round(float(np.mean(h5_all)), 4),
        "h5_07_24": round(float(np.mean(h5_hold)), 4),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
