"""McMaster18 训练入口。默认只预检，不改动 Kodak 或已有 σ=25 结果。"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "papers" / "ZS-HPD"
DATA = PAPER / "datasets" / "mcmaster18"
OLD = PAPER / "reports" / "_mcmaster_full"
GAUSSIAN = ROOT / "tools" / "run_consensus_full.py"
SEEDS = (1234, 2345, 3456)
PRESETS = {
    "main": {
        "gaussian_seeds": SEEDS,
        "poisson_orig_seed": 0,
        "poisson_split_seeds": (0, 1, 2),
        "run_root": "full",
    },
    "seedB": {
        "gaussian_seeds": (4567, 5678, 6789),
        "poisson_orig_seed": 3,
        "poisson_split_seeds": (3, 4, 5),
        "run_root": "seedB",
    },
}
NAMES = [f"McM{i:02d}" for i in range(1, 19)]
JOBS = ("g10", "g50", "p10", "p25", "p50")


def arms(preset="main"):
    cfg = PRESETS[preset]
    return ((cfg["poisson_orig_seed"], "orig"),) + tuple(
        (seed, "pois_split") for seed in cfg["poisson_split_seeds"])


ARMS = arms("main")

sys.path.insert(0, str(HERE.parent / "lambda_sweep"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(PAPER / "upstream"))
import run_lambda_sweep as poisson
from run_consensus_full import SRC, load_t


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_inputs(preset="main"):
    require(sorted(p.stem for p in DATA.glob("*.png")) == NAMES, f"检查 18 张原图 {DATA}")
    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    require(cfg["training"]["max_epoch"] == poisson.STEPS == 1500, "训练步数有变")
    if preset == "main":
        for seed in PRESETS[preset]["gaussian_seeds"]:
            run = OLD / f"r{seed}"
            state = json.loads((run / "state.json").read_text(encoding="utf-8"))
            require(state["status"] == "completed", f"σ=25 不完整 {run}")
            for name in NAMES:
                for kind in ("clean", "noisy", "denoised"):
                    f = run / "outputs" / kind / f"{name}.png"
                    require(f.is_file(), f"找不到 {f}")
    return {name: hashlib.sha256((DATA / f"{name}.png").read_bytes()).hexdigest()
            for name in NAMES}


def prepare(path, config):
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "protocol.json"
    if manifest.exists():
        require(json.loads(manifest.read_text(encoding="utf-8")) == config,
                f"配置或原图有变化，禁止混跑 {path}")
    else:
        require(not any(path.iterdir()), f"目录有未知内容 {path}")
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=2)


def train_gaussian(path, level, count, preset="main"):
    # 引擎同时读 images.jsonl 和 state.json。两者不同步时停止，避免噪声队列错位。
    seeds = PRESETS[preset]["gaussian_seeds"]
    for seed in seeds:
        run = path / f"r{seed}"
        log, state = run / "images.jsonl", run / "state.json"
        saved = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
        rows = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        done = {json.loads(r)["name"] for r in rows}
        require(done == set(saved.get("completed_images", [])), f"进度不一致 {run}")
        for filename in done:
            require((path / "noise_cache" / (Path(filename).stem + ".pt")).is_file(),
                    f"缺少噪声缓存 {filename}")
            for kind in ("clean", "noisy", "denoised"):
                require((run / "outputs" / kind / filename).is_file(), f"输出缺失 {run} {filename}")
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(GAUSSIAN), "--data", str(DATA),
                    "--out", str(path), "--level", str(level), "--limit", str(count),
                    "--seeds", ",".join(map(str, seeds)), "--reuse"], cwd=ROOT, check=True)


def save_array(path, array):
    require(np.isfinite(array).all(), f"非有限值 {path}")
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as f:
        np.save(f, array, allow_pickle=False)
    tmp.replace(path)


def read_array(path):
    a = np.load(path, allow_pickle=False)
    require(a.shape == (1, 3, 256, 256) and a.dtype == np.float32 and np.isfinite(a).all(),
            f"数组无效 {path}")
    return a


def train_poisson(path, level, count, preset="main"):
    arms_list = arms(preset)
    for i, name in enumerate(NAMES[:count], 1):
        gt = load_t(DATA / f"{name}.png").cuda()
        noise = path / f"{name}_noisy.npy"
        files = [path / f"{name}_s{s}_{arm}_pred.npy" for s, arm in arms_list]
        if noise.exists():
            y = torch.from_numpy(read_array(noise)).cuda()
        else:
            require(not any(f.exists() for f in files), f"已有预测但输入缺失 {name}")
            poisson.seed_all(i)
            y = poisson.add_noise(gt, "poisson", level)
            save_array(noise, y.cpu().numpy())
        counts = (y * level).round()
        require((y * level - counts).abs().max() < 2e-5 and y.min() >= 0, f"泊松输入异常 {name}")
        ds = poisson.tools.content_aware_downsample_larger_region(y)
        for (sd, arm), dest in zip(arms_list, files):
            if dest.exists():
                read_array(dest)
                continue
            # 只有原始空间配对需要像素库。拆分训练会在 train 内独立重设随机种子。
            bank = None
            if arm == "orig":
                poisson.seed_all(6000 + 5000 * sd + i)
                with torch.no_grad():
                    bank = poisson.tools.build_random_blank(
                        y, patch_size=9, M=poisson.MG, num_random_candidates_per_anchor=1024,
                        similarity_metric="l1", anchor_processing_batch_size=512,
                        sigma=poisson.SG, device=y.device)
            pred, sec = poisson.train(level, sd, i, gt, y, counts, ds, arm, bank)
            save_array(dest, pred.detach().cpu().numpy())
            print(f"λ={level} {i}/{count} {name} s{sd} {arm} {sec:.1f}s", flush=True)
            del pred, bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "run", "all"), nargs="?", default="check")
    parser.add_argument("--jobs", nargs="+", choices=JOBS)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="main")
    args = parser.parse_args()
    if args.preset != "main" and args.mode != "run":
        parser.error("--preset seedB 只支持 run 模式")
    hashes = inspect_inputs(args.preset)
    require(torch.cuda.is_available(), "需要 CUDA")
    print(f"{torch.__version__} / {torch.cuda.get_device_name(0)} / McMaster18 / σ25 54 份预测")
    print("高斯 108 次 + 泊松 216 次，均为 1500 步。")
    if args.mode in ("check", "all") and args.jobs:
        parser.error("--jobs 只能用于 smoke 或 run")
    if args.mode in ("check", "all"):
        # 先校验历史结果。试跑和正式运行均独立评分，任一步出错就停止。
        command = [sys.executable, "-X", "utf8", "-B", "-u"]
        evaluate = command + [str(HERE / "evaluate_matrix.py")]
        subprocess.run(evaluate + ["check"], cwd=ROOT, check=True)
        if args.mode == "all":
            for mode, scoring in (("smoke", "smoke"), ("run", "full")):
                subprocess.run(command + [str(HERE / "run_matrix.py"), mode], cwd=ROOT, check=True)
                subprocess.run(evaluate + [scoring], cwd=ROOT, check=True)
        return
    smoke = args.mode == "smoke"
    count = 1 if smoke else len(NAMES)
    jobs = args.jobs or (("g10", "p10") if smoke else JOBS)
    for job in jobs:
        path = HERE / "run" / ("smoke" if smoke else PRESETS[args.preset]["run_root"]) / job
        level = int(job[1:])
        config = {"job": job, "images": count, "sha256": hashes, "steps": 1500,
                  "crop": 256,
                  "seeds": (list(PRESETS[args.preset]["gaussian_seeds"]) if job[0] == "g"
                            else list(PRESETS[args.preset]["poisson_split_seeds"]))}
        if args.preset != "main":
            config["preset"] = args.preset
            if job[0] == "p":
                config["poisson_orig_seed"] = PRESETS[args.preset]["poisson_orig_seed"]
        prepare(path, config)
        print(f"开始 {job} → {path}", flush=True)
        if job.startswith("g"):
            train_gaussian(path, level, count, args.preset)
        else:
            train_poisson(path, level, count, args.preset)
        print(f"{job} 训练完成", flush=True)


if __name__ == "__main__":
    main()
