"""只读验收已有数据，或汇总已完成的 McMaster/Kodak 同图实验。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from run_matrix import (DATA, HERE, JOBS, NAMES, OLD, PRESETS, arms, inspect_inputs,
                        read_array, require)

BASE = HERE.parent
sys.path.insert(0, str(BASE))
from analyze_combo import GAIN, gauss_hp, psnr, ssim
from sigma_sweep.sigma_sweep import h5
from run_consensus_full import load_np

ALL = ("g10", "g25", "g50", "p10", "p25", "p50")


def gain(x):
    return np.clip(x + (GAIN - 1) * gauss_hp(x), 0, 1)


def gaussian(path, name, gt, level, seeds):
    predictions = []
    cache = torch.load(path / "noise_cache" / f"{name}.pt", map_location="cpu", weights_only=True)
    noisy = (cache[0] * 255 + 0.5).clamp(0, 255).byte().numpy()
    for seed in seeds:
        run = path / f"r{seed}"
        state = json.loads((run / "state.json").read_text(encoding="utf-8"))
        require(state["status"] == "completed", f"训练未完成 {run}")
        log = [json.loads(line) for line in (run / "images.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = [r for r in log if r["name"] == f"{name}.png"]
        require(len(rows) == 1 and rows[0]["steps"] == 1500 and
                rows[0]["seed"] == seed * 1000 + NAMES.index(name), f"训练记录异常 {run} {name}")
        out = run / "outputs"
        for kind in ("clean", "noisy", "denoised"):
            with Image.open(out / kind / f"{name}.png") as im:
                require(im.size == (256, 256) and im.mode == "RGB", f"图像规格错误 {run} {name}")
                pixels = np.array(im).transpose(2, 0, 1)
            if kind == "clean":
                require(np.array_equal(pixels, np.rint(gt * 255)), f"原图不匹配 {run} {name}")
            elif kind == "noisy":
                require(np.array_equal(pixels, noisy), f"噪声不匹配 {run} {name}")
            else:
                predictions.append((pixels.astype(np.float32) / 255).astype(np.float64))
    # 对齐 Kodak 的 sigma_sweep，逐次增益和裁幅反演后再平均。
    combo = np.mean([h5(gain(x), level) for x in predictions], axis=0)
    return predictions, combo


def poisson(path, name, level, arms_list):
    noisy = read_array(path / f"{name}_noisy.npy")
    # GPU 的浮点除法会产生舍入误差，检查还原后的计数。
    counts = noisy * level
    require(noisy.min() >= 0 and np.max(np.abs(counts - np.rint(counts))) < 2e-5,
            f"计数异常 {path} {name}")
    preds = [read_array(path / f"{name}_s{sd}_{arm}_pred.npy")[0] for sd, arm in arms_list]
    require(all(0 <= x.min() and x.max() <= 1 for x in preds), f"预测越界 {path} {name}")
    return preds[:1], gain(np.mean(preds[1:], axis=0))


def score(job, name, gt, baselines, combo):
    return row("McMaster18", job, name, np.mean([psnr(gt, x) for x in baselines]),
               psnr(gt, combo), np.mean([ssim(gt, x) for x in baselines]), ssim(gt, combo))


def row(dataset, job, name, base, combo, base_ssim, combo_ssim):
    values = dict(baseline_psnr=base, combo_psnr=combo, delta_psnr=combo-base,
                  baseline_ssim=base_ssim, combo_ssim=combo_ssim, delta_ssim=combo_ssim-base_ssim)
    require(np.isfinite(list(values.values())).all(), f"指标异常 {job} {name}")
    return dict(dataset=dataset, job=job, image=name, **values)


def kodak(job):
    if job.startswith("g"):
        path = BASE / "sigma_sweep" / f"per_image_sigma{job[1:]}.csv"
        fields = ("baseline_psnr", "x_h5_psnr", "baseline_ssim", "x_h5_ssim")
    elif job == "p50":
        path = BASE / "per_image_poisson_consensus.csv"
        fields = ("orig0_psnr", "cons_gain_psnr", "orig0_ssim", "cons_gain_ssim")
    else:
        path = BASE / "lambda_sweep" / f"per_image_lambda{job[1:]}.csv"
        fields = ("baseline_psnr", "combo_psnr", "baseline_ssim", "combo_ssim")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [row("Kodak24", job, r["image"], *(float(r[k]) for k in fields))
                for r in csv.DictReader(f)]
    require(sorted(r["image"] for r in rows) == [f"kodim{i:02d}" for i in range(1, 25)],
            f"Kodak 列表异常 {path}")
    return rows


def summarize(rows):
    values = np.array([r["delta_psnr"] for r in rows])
    rng = np.random.default_rng(20261214)
    lo, hi = np.percentile(rng.choice(values, (20000, len(rows))).mean(1), [2.5, 97.5])
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith(("_psnr", "_ssim"))}
    result = dict(dataset=rows[0]["dataset"], job=rows[0]["job"], images=len(rows),
                  **means, wins=int((values > 0).sum()), median=float(np.median(values)),
                  ci_low=float(lo), ci_high=float(hi))
    print(f"{result['dataset']} {result['job']} {result['baseline_psnr']:.4f} -> "
          f"{result['combo_psnr']:.4f} ({values.mean():+.4f}), {result['wins']}/{len(rows)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=["check", "smoke", "full"])
    parser.add_argument("--preset", choices=tuple(PRESETS), default="main")
    args = parser.parse_args()
    if args.preset != "main" and args.mode != "full":
        parser.error("--preset seedB 只支持 full 模式")
    hashes = inspect_inputs(args.preset)
    groups = [] if args.mode == "smoke" else (
        [kodak(job) for job in ALL] if args.preset == "main" else [])
    jobs = {"check": ("g25",), "smoke": ("g10", "p10"), "full": ALL}[args.mode]
    names = NAMES[:1] if args.mode == "smoke" else NAMES
    for job in jobs:
        path = (OLD if job == "g25" and args.preset == "main"
                else HERE / "run" / PRESETS[args.preset]["run_root"] / job)
        if job in JOBS:
            meta = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
            expected_seeds = (list(PRESETS[args.preset]["gaussian_seeds"]) if job[0] == "g"
                              else list(PRESETS[args.preset]["poisson_split_seeds"]))
            require(meta["sha256"] == hashes and meta["images"] == len(names) and
                    meta["job"] == job and meta["steps"] == 1500 and meta["crop"] == 256 and
                    meta["seeds"] == expected_seeds,
                    f"实验协议不匹配 {path}")
            if args.preset != "main":
                require(meta.get("preset") == args.preset, f"预设标记不匹配 {path}")
                if job[0] == "p":
                    require(meta.get("poisson_orig_seed") ==
                            PRESETS[args.preset]["poisson_orig_seed"],
                            f"泊松 orig 种子不匹配 {path}")
        rows = []
        for name in names:
            gt = load_np(DATA / f"{name}.png")
            level = int(job[1:])
            if job.startswith("g"):
                preds, combo = gaussian(path, name, gt, level,
                                        PRESETS[args.preset]["gaussian_seeds"])
            else:
                gt = gt.astype(np.float32)
                preds, combo = poisson(path, name, level, arms(args.preset))
            rows.append(score(job, name, gt, preds, combo))
        groups.append(rows)
    results = [summarize(rows) for rows in groups]
    if args.mode == "check":
        expected = [0.3980, 0.4552, 0.9386, 0.6062, 0.8348, 1.1170, 1.2266]
        require(np.allclose([r["delta_psnr"] for r in results], expected, atol=0.000051, rtol=0),
                "现有数据与参考结果不一致")
    if args.mode != "full":
        return
    output = HERE / "results" if args.preset == "main" else HERE / "results" / args.preset
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("per_image.csv", sum(groups, [])), ("matrix.csv", results)):
        target = output / filename
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(target)
    print(output)


if __name__ == "__main__":
    main()
