from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, color, edge):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=color, edgecolor=edge, linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=9.2, color="#1a1a1a", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=12,
        linewidth=1.35, color="#555555",
        shrinkA=0, shrinkB=0,
    ))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    blue_fill, blue_edge = "#dce9f7", "#2f5d8a"
    orange_fill, orange_edge = "#fde3cf", "#a6531f"
    gray_fill, gray_edge = "#f0f0f0", "#666666"
    green_fill, green_edge = "#dff0d8", "#3d6b35"

    # Input
    box(ax, 0.25, 2.85, 1.9, 1.0, "Noisy\nimage $y$", gray_fill, gray_edge)
    arrow(ax, 2.15, 3.35, 2.55, 3.35)
    ax.plot([2.55, 2.55], [2.15, 5.15], color="#555555", lw=1.35)
    arrow(ax, 2.55, 5.15, 2.85, 5.15)
    arrow(ax, 2.55, 2.15, 2.85, 2.15)

    # Gaussian branch
    ax.text(2.85, 6.05, "Gaussian branch", fontsize=10, fontweight="bold", color=blue_edge)
    box(ax, 2.85, 4.65, 2.0, 1.0, "3× ZS-HPD\ntraining\n(same noise)", blue_fill, blue_edge)
    box(ax, 5.15, 4.65, 1.75, 1.0, "K=3\nconsensus", blue_fill, blue_edge)
    box(ax, 7.20, 4.65, 2.05, 1.0, "High-frequency\ngain ($g=1.05$)", blue_fill, blue_edge)
    box(ax, 9.55, 4.65, 2.25, 1.0, "H5 clipped-\nGaussian correction", blue_fill, blue_edge)
    box(ax, 12.10, 4.65, 1.45, 1.0, "Denoised\noutput", green_fill, green_edge)

    # Poisson branch
    ax.text(2.85, 0.85, "Poisson branch", fontsize=10, fontweight="bold", color=orange_edge)
    box(ax, 2.85, 1.65, 2.0, 1.0, "Binomial count\nsplit ($p=0.5$)", orange_fill, orange_edge)
    box(ax, 5.15, 1.65, 1.75, 1.0, "3× ZS-HPD\ntraining", orange_fill, orange_edge)
    box(ax, 7.20, 1.65, 1.75, 1.0, "K=3\nconsensus", orange_fill, orange_edge)
    box(ax, 9.25, 1.65, 2.05, 1.0, "High-frequency\ngain ($g=1.05$)", orange_fill, orange_edge)
    box(ax, 11.60, 1.65, 1.45, 1.0, "Denoised\noutput", green_fill, green_edge)

    for x1, x2 in [(4.85, 5.15), (6.90, 7.20), (9.25, 9.55), (11.80, 12.10)]:
        arrow(ax, x1, 5.15, x2, 5.15)
    for x1, x2 in [(4.85, 5.15), (6.90, 7.20), (8.95, 9.25), (11.30, 11.60)]:
        arrow(ax, x1, 2.15, x2, 2.15)

    ax.text(0.25, 0.35,
            "H5: clipped-Gaussian only.  Count splitting: Poisson counts only.  "
            "The two branches are mutually exclusive.",
            fontsize=8.8, color="#555555")

    fig.tight_layout()
    out = FIG / "pipeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
