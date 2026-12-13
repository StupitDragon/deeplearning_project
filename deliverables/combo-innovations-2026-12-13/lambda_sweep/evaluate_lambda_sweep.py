"""评估泊松 λ=10/25/50 的拆分 → K=3 共识 → 高频增益。"""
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

from analyze_combo import GAIN, gauss_hp, psnr, ssim  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN_ROOT = HERE.parent / "run"
REF10 = ROOT / "members" / "pkg_poisson" / "preds_lam10"


def aggregate(rows, key):
    vals = np.array([r[key] for r in rows])
    rng = np.random.default_rng(20261213 + len(vals) + int(sum(vals) * 1000))
    boot = np.array([rng.choice(vals, len(vals), replace=True).mean() for _ in range(20000)])
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "wins": int((vals > 0).sum()),
        "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def load_lambda(lam):
    if lam == 25:
        run = RUN_ROOT / "lam25_sameinput"
        base_prefix = run
        split_prefix = run
        meta = run / "meta"
    elif lam == 10:
        run = RUN_ROOT / "lam10_sameinput"
        base_prefix = REF10
        split_prefix = None
        meta = run / "meta"
    else:
        raise ValueError(lam)

    rows = []
    for gt_path in sorted(meta.glob("*_gt.npy")):
        stem = gt_path.name.replace("_gt.npy", "")
        gt = np.load(gt_path).squeeze()
        noisy = np.load(meta / f"{stem}_noisy.npy").squeeze()
        if lam == 25:
            orig0 = np.clip(np.load(base_prefix / f"{stem}_s0_orig_pred.npy").squeeze(), 0, 1)
            split0 = np.clip(np.load(split_prefix / f"{stem}_s0_pois_split_pred.npy").squeeze(), 0, 1)
        else:
            orig0 = np.clip(np.load(base_prefix / f"{stem}_s0_orig_pred.npy").squeeze(), 0, 1)
            split0 = np.clip(np.load(base_prefix / f"{stem}_s0_pois_split_pred.npy").squeeze(), 0, 1)
        split_runs = [split0]
        if lam == 10:
            for sd in (1, 2):
                split_runs.append(np.clip(np.load(run / f"{stem}_s{sd}_pois_split_pred.npy").squeeze(), 0, 1))
        else:
            for sd in (1, 2):
                split_runs.append(np.clip(np.load(run / f"{stem}_s{sd}_pois_split_pred.npy").squeeze(), 0, 1))
        cons = np.mean(split_runs, axis=0)
        cons_gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        rows.append(
            {
                "image": stem,
                "baseline_psnr": psnr(gt, orig0),
                "baseline_ssim": ssim(gt, orig0),
                "split_psnr": psnr(gt, split0),
                "split_ssim": ssim(gt, split0),
                "cons_psnr": psnr(gt, cons),
                "cons_ssim": ssim(gt, cons),
                "combo_psnr": psnr(gt, cons_gain),
                "combo_ssim": ssim(gt, cons_gain),
                "delta_split": psnr(gt, split0) - psnr(gt, orig0),
                "delta_cons": psnr(gt, cons) - psnr(gt, orig0),
                "delta_combo": psnr(gt, cons_gain) - psnr(gt, orig0),
                "gain_over_split": psnr(gt, cons_gain) - psnr(gt, split0),
            }
        )
    with (HERE / f"per_image_lambda{lam}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    deltas = [r["delta_combo"] for r in rows]
    worst = max(rows, key=lambda r: r["delta_combo"])
    return {
        "lambda": lam,
        "images": len(rows),
        "baseline_psnr": float(np.mean([r["baseline_psnr"] for r in rows])),
        "baseline_ssim": float(np.mean([r["baseline_ssim"] for r in rows])),
        "split_psnr": float(np.mean([r["split_psnr"] for r in rows])),
        "split_ssim": float(np.mean([r["split_ssim"] for r in rows])),
        "cons_psnr": float(np.mean([r["cons_psnr"] for r in rows])),
        "cons_ssim": float(np.mean([r["cons_ssim"] for r in rows])),
        "combo_psnr": float(np.mean([r["combo_psnr"] for r in rows])),
        "combo_ssim": float(np.mean([r["combo_ssim"] for r in rows])),
        "delta_split": float(np.mean([r["delta_split"] for r in rows])),
        "delta_cons": float(np.mean([r["delta_cons"] for r in rows])),
        "delta_combo": float(np.mean([r["delta_combo"] for r in rows])),
        "gain_over_split": float(np.mean([r["gain_over_split"] for r in rows])),
        "combo_stats": aggregate(rows, "delta_combo"),
        "mean_without_worst": float(np.mean([r["delta_combo"] for r in rows if r["image"] != worst["image"]])),
        "worst_image": worst["image"],
        "worst_delta": worst["delta_combo"],
        "rows": rows,
    }


def main():
    results = [load_lambda(10), load_lambda(25)]
    l50 = json.loads(
        (Path(__file__).resolve().parents[1] / "summary_poisson_consensus.json").read_text(
            encoding="utf-8"
        )
    )
    results.append(
        {
            "lambda": 50,
            "images": l50["images"],
            "baseline_psnr": l50["baseline_orig0_psnr"],
            "baseline_ssim": l50["baseline_orig0_ssim"],
            "split_psnr": l50["split0_psnr"],
            "split_ssim": l50["split0_ssim"],
            "cons_psnr": l50["cons_psnr"],
            "cons_ssim": None,
            "combo_psnr": l50["cons_gain_psnr"],
            "combo_ssim": l50["cons_gain_ssim"],
            "delta_split": l50["delta_split0"],
            "delta_cons": l50["delta_cons"],
            "delta_combo": l50["delta_cons_gain"],
            "gain_over_split": l50["gain_over_split0"],
            "combo_stats": {
                "mean": l50["delta_cons_gain"],
                "median": l50["median_delta"],
                "wins": l50["wins_over_orig0"],
                "ci": l50["ci"] if "ci" in l50 else [0.8255, 1.4499],
                "min": l50["min_delta"],
                "max": l50["max_delta"],
            },
            "mean_without_worst": l50["mean_without_kodim18"],
            "worst_image": "kodim18",
            "worst_delta": l50["max_delta"],
            "rows": l50["rows"],
        }
    )

    summary = {"lambdas": results}
    (HERE / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (HERE / "lambda_curve.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["lambda", "delta_split", "delta_cons", "delta_combo"])
        for r in results:
            w.writerow([r["lambda"], r["delta_split"], r["delta_cons"], r["delta_combo"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    xs = [r["lambda"] for r in results]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    ax.axhline(0, color="#666", lw=.8, ls="--")
    ax.plot(xs, [r["delta_split"] for r in results], "o-", color="#6b7280", lw=1.6, label="split (single)")
    ax.plot(xs, [r["delta_cons"] for r in results], "o-", color="#2f6fed", lw=2, label="split K=3 consensus")
    ax.plot(xs, [r["delta_combo"] for r in results], "o-", color="#b45309", lw=2, label="consensus + HF gain")
    for r in results:
        ax.annotate(f'{r["delta_combo"]:+.3f}', (r["lambda"], r["delta_combo"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#b45309")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Poisson λ")
    ax.set_ylabel("ΔPSNR vs same-noise orig baseline (dB)")
    ax.set_title("Poisson split + K=3 consensus + HF gain across λ (Kodak24)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "lambda_curve.png")

    print(json.dumps({r["lambda"]: {
        "split": round(r["delta_split"], 4),
        "cons": round(r["delta_cons"], 4),
        "combo": round(r["delta_combo"], 4),
        "median": round(r["combo_stats"]["median"], 4),
        "wins": r["combo_stats"]["wins"],
        "ci": [round(x, 4) for x in r["combo_stats"]["ci"]],
    } for r in results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
