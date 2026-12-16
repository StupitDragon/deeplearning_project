"""用归档浮点输出核对 ZS-HPD 单模块结果，按图配对并汇总区域误差。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PAPER = Path(__file__).resolve().parents[1] / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "upstream"))
from utils import ssim_torch  # noqa: E402

OUT = PAPER / "reports" / "_module_screen_20261212"
PARAMS = {"baseline": 126195, "wave": 127639, "simplegate": 130084, "direction": 127348,
          "dynamic": 126588, "neighbors": 127348}
NAMES = [f"kodim{i:02d}" for i in range(1, 7)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def windows(x, size):
    # 对称扩展，与调研时 scipy.ndimage 的 reflect 边界相同。
    padded = np.pad(x, size // 2, mode="symmetric")
    return np.lib.stride_tricks.sliding_window_view(padded, (size, size))


def masks(rgb):
    y = rgb @ np.array([0.299, 0.587, 0.114])
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    patches = windows(y, 3)
    dx, dy = [(patches * k).sum(axis=(-1, -2)) for k in (kernel, kernel.T)]
    u, v, w = [windows(z, 5).mean(axis=(-1, -2)) for z in (dx * dx, dy * dy, dx * dy)]
    power = u + v
    coherence = ((u - v) ** 2 + 4 * w * w) / (power ** 2 + 1e-12)
    low, high = np.quantile(power, [0.25, 0.75])
    strong = power >= high
    return {"strong": strong, "edge": strong & (coherence >= 0.5),
            "texture": strong & (coherence < 0.5), "flat": power <= low,
            "repeat": strong & repeats(y)}


def repeats(y):
    # 与调研附录 B 相同：16×16 窗口内步长 2 的 5×5 亮度块，归一化相关 ≥0.85，两块相隔至少 6 像素。
    pos = np.indices((8, 8)).reshape(2, 64).T * 2
    apart = np.max(abs(pos[:, None] - pos[None, :]), axis=-1) >= 6
    p = np.lib.stride_tricks.sliding_window_view(np.pad(y, 2, mode="reflect"), (5, 5))[::2, ::2]
    p = p.reshape(16, 8, 16, 8, 25).transpose(0, 2, 1, 3, 4).reshape(-1, 64, 25)
    p = p - p.mean(-1, keepdims=True)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-12)
    match = (((p @ p.transpose(0, 2, 1)) >= 0.85) & apart).any(-1)
    return match.reshape(16, 16, 8, 8).transpose(0, 2, 1, 3).reshape(128, 128).repeat(2, 0).repeat(2, 1)


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def measure(folder, name, image, ref):
    record = read(folder / f"{name}.json")
    check(record["paired"] == ref["paired"], f"{name} 配对信息不同")
    data = torch.load(folder / "outputs" / f"{name}.pt", map_location="cpu", weights_only=True)
    clean, pred = data["clean"], data["prediction"]
    check(clean.shape == pred.shape == (1, 3, 256, 256), f"{name} 尺寸错误")
    check(sha(clean) == record["paired"]["clean"] and sha(pred) == record["prediction"],
          f"{name} 浮点输出哈希不符")
    with Image.open(PAPER / "datasets" / "kodak24" / f"{name}.png") as im:
        a, b = (im.width - 256) // 2, (im.height - 256) // 2
        crop = np.asarray(im.convert("RGB").crop((a, b, a + 256, b + 256)), dtype=np.float32) / 255
    check(np.array_equal(clean[0].numpy().transpose(1, 2, 0), crop), f"{name} 参考图不符")
    err = (clean.double() - pred.double()).square().mean(1)[0].numpy()
    psnr = -10 * math.log10(err.mean())
    ssim = ssim_torch(pred, clean).item()
    dp, ds = abs(psnr - record["psnr"]), abs(ssim - record["ssim"])
    check(dp < 1e-5 and ds < 1e-5, f"{name} 重算偏差 {dp} / {ds}")
    check(round(record["psnr"], 4) == image["psnr_final"] and
          round(record["ssim"], 4) == image["ssim_final"], f"{name} 训练日志与浮点记录不同")
    regions = masks(crop.astype(np.float64))
    return {"image": name, "psnr": record["psnr"], "ssim": record["ssim"],
            "seconds": image["time_s"], "peak_mb": image["peak_mem_mb"], "scale": record["scale"],
            "psnr_check": dp, "ssim_check": ds,
            "mse": {key: float(err[mask].mean()) for key, mask in regions.items()}}


def collect(root, variant, baseline):
    folder = root / variant
    cfg = read(folder / "config.json")
    source = read(PAPER / "experiments" / "zs-hpd-20261130-161805-99ef" / "config.json")
    source["experiment"] = cfg["experiment"]
    source["arch"]["variant"] = variant
    check(cfg == source and cfg["experiment"]["seed"] == int(root.name), "实验条件不符")
    state = read(folder / "state.json")
    check(state["status"] == "completed" and state["device"].startswith("cuda"), "未完成 GPU 训练")
    images = read_lines(folder / "images.jsonl")
    check([i["name"] for i in images] == [n + ".png" for n in NAMES], "图片集合或顺序不符")
    metrics = read_lines(folder / "metrics.jsonl")
    rows = []
    for i, (name, image) in enumerate(zip(NAMES, images)):
        check(image["params"] == PARAMS[variant] and image["steps"] == 1500
              and not image["early_stopped"] and image["seed"] == int(root.name) * 1000 + i,
              f"{name} 参数量、种子或步数不符")
        samples = {}
        for m in metrics:
            # 断点续跑会重写断点之后的记录：保留最后一条，并要求被覆盖记录的损失与它相同。
            if m["image"] == image["name"]:
                check(m["step"] not in samples or samples[m["step"]]["loss"] == m["loss"],
                      f"{name} 第 {m['step']} 步续跑前后损失不同")
                samples[m["step"]] = m
        check(list(samples) == list(range(50, 1501, 50))
              and all(math.isfinite(m["loss"]) for m in samples.values()), f"{name} 迭代日志异常")
        row = measure(folder, name, image, read(root / "baseline" / f"{name}.json"))
        base = row if baseline is None else baseline["rows"][i]
        row.update(delta_psnr=row["psnr"] - base["psnr"], delta_ssim=row["ssim"] - base["ssim"])
        row["mse_change_pct"] = {k: (v / base["mse"][k] - 1) * 100 for k, v in row["mse"].items()}
        rows.append(row)
    delta = [r["delta_psnr"] for r in rows]
    summary = {k: statistics.mean(r[k] for r in rows)
               for k in ["psnr", "ssim", "delta_psnr", "delta_ssim", "seconds"]}
    summary.update(median_delta=statistics.median(delta), wins=sum(v > 0 for v in delta),
                   peak_mb=max(r["peak_mb"] for r in rows),
                   max_psnr_check=max(r["psnr_check"] for r in rows),
                   max_ssim_check=max(r["ssim_check"] for r in rows))
    summary["mse_change_pct"] = {
        k: statistics.mean(r["mse_change_pct"][k] for r in rows) for k in rows[0]["mse"]
    }
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--variants", nargs="+", choices=list(PARAMS)[1:], default=list(PARAMS)[1:])
    ap.add_argument("--save", action="store_true", help="所有组完成后保存汇总")
    opts = ap.parse_args()
    root = opts.out / str(opts.seed)
    torch.set_num_threads(2)
    results = {}
    for variant in ["baseline", *opts.variants]:
        result = collect(root, variant, results.get("baseline"))
        results[variant] = result
        print(variant, result["summary"])
        print("逐图 PSNR 增量", [round(r["delta_psnr"], 5) for r in result["rows"]])
        print("残差系数", [round(r["scale"], 5) for r in result["rows"] if r["scale"] is not None])
    if opts.save:
        check(set(results) == set(PARAMS), "请在全组完成后保存")
        dest = root / "scores.json"
        content = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if dest.exists():
            check(dest.read_text(encoding="utf-8") == content, "新旧汇总不符，请检查数据")
        else:
            dest.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
