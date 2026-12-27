import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from analyze_combo import GAIN, gauss_hp, h5, load_np, psnr

PAPER = Path(r"E:\Paper\papers\ZS-HPD")
DATA = PAPER / "datasets" / "kodak24"
RUNS = [PAPER / "reports" / "_consensus_s50" / f"r{s}" / "outputs" / "denoised"
        for s in (1234, 2345, 3456)]


def gain(x):
    return np.clip(x + (GAIN - 1) * gauss_hp(x), 0, 1)


def main():
    names = [f"kodim{i:02d}" for i in range(1, 25)]
    acc = {k: [] for k in ("base", "C", "G", "H", "CG", "CH", "GH", "CGH")}
    for name in names:
        gt = load_np(DATA / f"{name}.png")
        outs = [load_np(run / f"{name}.png") for run in RUNS]
        cons = np.mean(outs, axis=0)
        acc["base"].append(np.mean([psnr(gt, x) for x in outs]))
        acc["C"].append(psnr(gt, cons))
        acc["G"].append(np.mean([psnr(gt, gain(x)) for x in outs]))
        acc["H"].append(np.mean([psnr(gt, h5(x)) for x in outs]))
        acc["CG"].append(psnr(gt, gain(cons)))
        acc["CH"].append(psnr(gt, h5(cons)))
        acc["GH"].append(np.mean([psnr(gt, h5(gain(x))) for x in outs]))
        acc["CGH"].append(psnr(gt, h5(gain(cons))))
    base = float(np.mean(acc["base"]))
    print(f"baseline {base:.4f}")
    for key in ("C", "G", "H", "CG", "CH", "GH", "CGH"):
        val = float(np.mean(acc[key]))
        print(f"{key} {val:.4f} delta {val - base:+.4f}")


if __name__ == "__main__":
    main()
