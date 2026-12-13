"""为组合实验工作台生成图片资产与 data.js。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

from analyze_combo import GAIN, X_RUNS, gauss_hp, h5, load_np, psnr, ssim  # noqa: E402

WEB = HERE / "web"
ASSETS = WEB / "assets"
REF = ROOT / "members" / "pkg_poisson" / "preds_lam50"
POISSON_RUN = HERE / "run" / "lam50_sameinput"


def jpg(array, rel):
    array = np.clip(np.asarray(array, dtype=np.float32).squeeze(), 0, 1)
    if array.ndim == 2:
        array = np.repeat(array[None], 3, axis=0)
    dest = WEB / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = (array.transpose(1, 2, 0) * 255).round().astype(np.uint8)
    Image.fromarray(img).save(dest, quality=88, optimize=True, progressive=True)
    return rel


def scores(gt, array):
    mse = float(np.mean((gt - array) ** 2))
    p = None if mse < 1e-12 else psnr(gt, array)
    return p, ssim(gt, array)


def build_gaussian():
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))["gaussian_s50"]
    rows = {r["image"]: r for r in summary["rows"]}
    images = []
    for path in sorted((X_RUNS[0] / "outputs" / "denoised").glob("*.png")):
        name = path.name
        stem = path.stem
        gt = load_np(X_RUNS[0] / "outputs" / "clean" / name)
        noisy = load_np(X_RUNS[0] / "outputs" / "noisy" / name)
        outs = [load_np(run / "outputs" / "denoised" / name) for run in X_RUNS]
        cons = np.mean(outs, axis=0)
        gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        h5_simple = h5(gain)
        h5_each = np.mean(
            [h5(np.clip(o + (GAIN - 1) * gauss_hp(o), 0, 1)) for o in outs], axis=0
        )
        h5_alone = h5(outs[0])
        variants = {
            "clean": ("干净图", gt),
            "noisy": ("噪声输入", noisy),
            "baseline": ("单次基线", outs[0]),
            "x_cons": ("X 共识", cons),
            "x_gain": ("共识+增益", gain),
            "x_h5": ("共识+增益+H5", h5_simple),
            "h5": ("H5 单独", h5_alone),
            "combo": ("组合（最佳顺序）", h5_each),
        }
        files, p, s = {}, {}, {}
        for key, (_, arr) in variants.items():
            files[key] = jpg(arr, f"assets/gaussian/{stem}_{key}.jpg")
            p[key], s[key] = scores(gt, arr)
        row = rows[stem]
        images.append(
            {
                "id": stem,
                "files": files,
                "psnr": p,
                "ssim": s,
                "delta": row["delta_best"],
                "paired": {
                    "baseline": row["baseline_psnr"],
                    "combo": row["x_each_gain_h5_psnr"],
                    "delta": row["delta_best"],
                    "baseline_ssim": row["baseline_ssim"],
                    "combo_ssim": row["x_best_ssim"],
                },
            }
        )
    return {
        "id": "gaussian",
        "label": "高斯 σ=50 · X + H5",
        "short": "Gaussian σ=50",
        "baseline_label": "单次 ZS-HPD",
        "combo_label": "X + H5",
        "baseline": summary["baseline_psnr"],
        "combo": summary["x_best_psnr"],
        "delta": summary["delta_best"],
        "ci": [0.6567, 1.3361],
        "ssim_baseline": summary["baseline_ssim"],
        "ssim_combo": summary["x_best_ssim"],
        "median": 0.7008,
        "wins": summary["wins_best"],
        "images": images,
        "variants": [
            {"id": "baseline", "label": "单次基线"},
            {"id": "x_cons", "label": "X 共识"},
            {"id": "x_gain", "label": "共识+增益"},
            {"id": "x_h5", "label": "共识+增益+H5"},
            {"id": "combo", "label": "组合（最佳顺序）"},
            {"id": "h5", "label": "H5 单独"},
            {"id": "noisy", "label": "噪声输入"},
            {"id": "clean", "label": "干净图"},
        ],
    }


def build_poisson():
    summary = json.loads(
        (HERE / "summary_poisson_consensus.json").read_text(encoding="utf-8")
    )
    rows = {r["image"]: r for r in summary["rows"]}
    images = []
    for gt_path in sorted((POISSON_RUN / "meta").glob("*_gt.npy")):
        stem = gt_path.name.replace("_gt.npy", "")
        gt = np.load(gt_path).squeeze()
        noisy = np.load(POISSON_RUN / "meta" / f"{stem}_noisy.npy").squeeze()
        orig0 = np.clip(np.load(REF / f"{stem}_s0_orig_pred.npy").squeeze(), 0, 1)
        split0 = np.clip(np.load(REF / f"{stem}_s0_pois_split_pred.npy").squeeze(), 0, 1)
        preds = [
            np.load(POISSON_RUN / f"{stem}_s{sd}_pois_split_pred.npy").squeeze()
            for sd in (0, 1, 2)
        ]
        cons = np.mean(preds, axis=0)
        gain = np.clip(cons + (GAIN - 1) * gauss_hp(cons), 0, 1)
        variants = {
            "clean": ("干净图", gt),
            "noisy": ("噪声输入", noisy),
            "baseline": ("orig 基线", orig0),
            "split": ("拆分单次", split0),
            "cons": ("K=3 共识", cons),
            "combo": ("K=3 + 高频", gain),
        }
        files, p, s = {}, {}, {}
        for key, (_, arr) in variants.items():
            files[key] = jpg(arr, f"assets/poisson/{stem}_{key}.jpg")
            p[key], s[key] = scores(gt, arr)
        row = rows[stem]
        images.append(
            {
                "id": stem,
                "files": files,
                "psnr": p,
                "ssim": s,
                "delta": row["delta_cons_gain"],
                "paired": {
                    "baseline": row["orig0_psnr"],
                    "combo": row["cons_gain_psnr"],
                    "delta": row["delta_cons_gain"],
                    "baseline_ssim": row["orig0_ssim"],
                    "combo_ssim": row["cons_gain_ssim"],
                },
            }
        )
    return {
        "id": "poisson",
        "label": "泊松 λ=50 · 拆分 K=3 + 高频",
        "short": "Poisson λ=50",
        "baseline_label": "orig 基线",
        "combo_label": "拆分 K=3 + 高频",
        "baseline": summary["baseline_orig0_psnr"],
        "combo": summary["cons_gain_psnr"],
        "delta": summary["delta_cons_gain"],
        "ci": [0.8255, 1.4499],
        "ssim_baseline": summary["baseline_orig0_ssim"],
        "ssim_combo": summary["cons_gain_ssim"],
        "median": summary["median_delta"],
        "wins": summary["wins_over_orig0"],
        "images": images,
        "variants": [
            {"id": "baseline", "label": "orig 基线"},
            {"id": "split", "label": "拆分单次"},
            {"id": "cons", "label": "K=3 共识"},
            {"id": "combo", "label": "K=3 + 高频"},
            {"id": "noisy", "label": "噪声输入"},
            {"id": "clean", "label": "干净图"},
        ],
    }


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    data = {"gaussian": build_gaussian(), "poisson": build_poisson()}
    (WEB / "data.js").write_text(
        "window.WORKBENCH_DATA = "
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print("images", len(data["gaussian"]["images"]) + len(data["poisson"]["images"]))
    print("data.js", (WEB / "data.js").stat().st_size)


if __name__ == "__main__":
    main()
