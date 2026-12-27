import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent / "figures"
STATS = Path(r"E:\Paper\papers\ZS-HPD\reports\consensus_stats.json")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})


def main() -> None:
    data = json.loads(STATS.read_text(encoding="utf-8"))
    k = np.arange(1, 6)
    k_delta = np.array([0.0000, 0.1367, 0.1834, 0.2070, 0.2213])
    g = np.array([item["g"] for item in data["g_curve"]])
    g_delta = np.array([item["delta"] for item in data["g_curve"]])

    fig_k, ax_k = plt.subplots(figsize=(5.2, 4.0))
    ax_k.plot(k, k_delta, "o-", color="#1f77b4", linewidth=2.8, markersize=6)
    ax_k.set_title("Consensus-run sensitivity")
    ax_k.set_xlabel("Consensus runs $K$")
    ax_k.set_ylabel(r"$\Delta$PSNR (dB)")
    ax_k.set_xticks(k)
    ax_k.set_ylim(0.0, 0.25)
    ax_k.grid(alpha=0.28)
    offsets = [(0.35, 0.005), (-0.25, 0.008), (-0.25, 0.008), (-0.25, 0.008), (-0.35, 0.008)]
    for x, y, (dx, dy) in zip(k, k_delta, offsets):
        ax_k.text(x + dx, y + dy, f"{y:.4f}", fontsize=9.5)
    fig_k.tight_layout(pad=0.6)
    fig_k.savefig(OUT_DIR / "k_sensitivity_en.png", dpi=220, bbox_inches="tight")
    plt.close(fig_k)

    fig_g, ax_g = plt.subplots(figsize=(5.2, 4.0))
    ax_g.plot(g, g_delta, color="#1f77b4", linewidth=2.8)
    ax_g.axvline(1.05, color="#d62728", linestyle="--", linewidth=2.0)
    ax_g.set_title("High-frequency gain sensitivity")
    ax_g.set_xlabel("High-frequency gain $g$")
    ax_g.set_ylabel(r"$\Delta$PSNR (dB)")
    ax_g.set_xlim(0.94, 1.31)
    ax_g.set_ylim(0.04, 0.305)
    ax_g.grid(alpha=0.28)
    fig_g.tight_layout(pad=0.6)
    fig_g.savefig(OUT_DIR / "g_sensitivity_en.png", dpi=220, bbox_inches="tight")
    plt.close(fig_g)


if __name__ == "__main__":
    main()
