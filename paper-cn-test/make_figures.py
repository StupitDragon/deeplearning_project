import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "deliverables" / "combo-innovations-2026-12-13" / "mcmaster" / "results"
ASSETS = ROOT.parent / "deliverables" / "combo-innovations-2026-12-13" / "web" / "assets"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    matrix = read_csv("matrix.csv")
    per_image = read_csv("per_image.csv")

    def delta(dataset, job):
        return float(next(r["delta_psnr"] for r in matrix
                          if r["dataset"] == dataset and r["job"] == job))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig. 2: gain vs noise level
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    levels = [10, 25, 50]
    for dataset, color, marker in (("Kodak24", "#1f77b4", "o"),
                                   ("McMaster18", "#d62728", "s")):
        g = [delta(dataset, f"g{x}") for x in levels]
        p = [delta(dataset, f"p{x}") for x in levels]
        axes[0].plot(levels, g, marker=marker, color=color, lw=2, label=dataset)
        axes[1].plot(levels, p, marker=marker, color=color, lw=2, label=dataset)
    axes[0].set_title("Gaussian noise")
    axes[0].set_xlabel(r"$\sigma$")
    axes[0].set_ylabel(r"$\Delta$PSNR (dB)")
    axes[0].set_xticks(levels)
    axes[1].set_title("Poisson noise")
    axes[1].set_xlabel(r"$\lambda$")
    axes[1].set_xticks(levels)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "gain_vs_level.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig. 3: per-image delta distribution
    jobs = ["g10", "g25", "g50", "p10", "p25", "p50"]
    data, labels, colors = [], [], []
    for job in jobs:
        for dataset in ("Kodak24", "McMaster18"):
            vals = [float(r["delta_psnr"]) for r in per_image
                    if r["dataset"] == dataset and r["job"] == job]
            data.append(vals)
            labels.append(("K" if dataset == "Kodak24" else "M") + "-" + job)
            colors.append("#9ecae1" if dataset == "Kodak24" else "#f4a582")

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    bp = ax.boxplot(data, patch_artist=True, widths=0.62,
                    medianprops=dict(color="black", lw=1.2),
                    flierprops=dict(marker=".", markersize=3, alpha=0.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.9)
    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(r"Per-image $\Delta$PSNR (dB)")
    ax.set_title("Per-image gain distribution")
    fig.tight_layout()
    fig.savefig(FIG / "per_image_delta.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig. 4: qualitative comparison
    rows = [
        ("Gaussian $\\sigma=50$", "gaussian", "kodim20"),
        ("Poisson $\\lambda=50$", "poisson", "kodim18"),
    ]
    variants = ["noisy", "baseline", "combo", "clean"]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4))
    for i, (row_label, folder, name) in enumerate(rows):
        for j, variant in enumerate(variants):
            img = Image.open(ASSETS / folder / f"{name}_{variant}.jpg").convert("RGB")
            axes[i, j].imshow(img)
            axes[i, j].axis("off")
            axes[i, j].set_title(variant.capitalize(), fontsize=9)
        axes[i, 0].text(-0.12, 0.5, row_label, transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "qualitative.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("saved:", FIG / "gain_vs_level.png")
    print("saved:", FIG / "per_image_delta.png")
    print("saved:", FIG / "qualitative.png")


if __name__ == "__main__":
    main()
