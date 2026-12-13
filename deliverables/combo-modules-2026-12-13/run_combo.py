"""把三个已筛模块组合起来跑一组配对实验。

组合：方向梯度（conv2）→ 小波子带残差（conv4）→ SimpleGate（conv4）。
基线、噪图、像素库和主干初值复用 _module_screen_20261212/1234/baseline，
组合组必须通过同一份 paired 审计，否则立即停止。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "papers" / "ZS-HPD"
sys.path.insert(0, str(PAPER / "reproduction"))
sys.path.insert(0, str(PAPER / "upstream"))
sys.path.insert(0, str(ROOT / "tools"))

import engine  # noqa: E402
import model as up_model  # noqa: E402
from candidate_blocks import Direction, Simple, Wave  # noqa: E402
from engine import ExperimentRunner  # noqa: E402
from run_module_screen import PairedRunner, digest, save_json  # noqa: E402

SOURCE = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef" / "config.json"
BASELINE = PAPER / "reports" / "_module_screen_20261212" / "1234" / "baseline"


class ComboCNN(torch.nn.Module):
    """主干保持不变；方向梯度在 conv2 后，小波 + SimpleGate 在 conv4 后。"""

    def __init__(self, backbone: torch.nn.Module, order: str = "wave_simple"):
        super().__init__()
        self.backbone = backbone
        self.order = order
        # 新增模块只在 CPU RNG 上初始化，不改变主干和后续 CUDA 随机流。
        with torch.random.fork_rng(devices=[]):
            self.direction = Direction()
            self.wave = Wave()
            self.simple = Simple()

    def forward(self, x):
        z = x
        for i in range(1, 8):
            z = self.backbone.act(getattr(self.backbone, f"conv{i}")(z))
            if i == 2:
                z = self.direction(z)
            if i == 4:
                if self.order == "wave_simple":
                    z = self.simple(self.wave(z))
                else:
                    z = self.wave(self.simple(z))
        return self.backbone.final(z) + x


_orig_build = engine.build_network
_orig_describe = engine.describe_arch


def combo_describe(cfg):
    desc = _orig_describe(cfg)
    if cfg.get("arch", {}).get("variant") == "combo":
        desc.update(
            variant="combo",
            label="组合 · 方向梯度 + 小波子带残差 + SimpleGate",
            receptive_field=None,
        )
    return desc


def combo_build(cfg, n_chan):
    if cfg.get("arch", {}).get("variant") != "combo":
        return _orig_build(cfg, n_chan)
    return ComboCNN(up_model.network(n_chan), order=cfg["arch"].get("order", "wave_simple"))


engine.build_network = combo_build
engine.describe_arch = combo_describe


class ComboRunner(PairedRunner):
    """复用单模块 runner 的输入/初值审计，只改组合组的评分落盘。"""

    baseline_dir = BASELINE

    def _evaluate(self, net, noisy, clean):
        psnr, ssim, pred = ExperimentRunner._evaluate(self, net, noisy, clean)
        self.audit.update(clean=digest(clean), final_rng=digest(torch.cuda.get_rng_state()))
        ref = json.loads((self.baseline_dir / (self.stem + ".json")).read_text(encoding="utf-8"))
        if ref["paired"] != self.audit:
            raise RuntimeError(f"{self.stem} 输入、初值或随机数流与基线不一致")
        torch.save(
            {"clean": clean.cpu(), "prediction": pred.cpu()},
            self.out_dir / (self.stem + ".pt"),
        )
        save_json(
            self.exp_dir / (self.stem + ".json"),
            {
                "paired": self.audit,
                "psnr": psnr,
                "ssim": ssim,
                "prediction": digest(pred),
                "scale_direction": net.direction.alpha.tanh().item(),
                "scale_wave": net.wave.alpha.tanh().item(),
                "scale_simple": net.simple.alpha.tanh().item(),
            },
        )
        return psnr, ssim, pred


def score(exp_dir: Path, baseline_dir: Path, out_csv: Path, out_json: Path):
    rows = []
    for path in sorted(exp_dir.glob("kodim*.json")):
        cur = json.loads(path.read_text(encoding="utf-8"))
        ref = json.loads((baseline_dir / path.name).read_text(encoding="utf-8"))
        rows.append(
            {
                "image": path.stem,
                "psnr_baseline": ref["psnr"],
                "psnr_combo": cur["psnr"],
                "delta_psnr": cur["psnr"] - ref["psnr"],
                "ssim_baseline": ref["ssim"],
                "ssim_combo": cur["ssim"],
                "delta_ssim": cur["ssim"] - ref["ssim"],
                "scale_direction": cur["scale_direction"],
                "scale_wave": cur["scale_wave"],
                "scale_simple": cur["scale_simple"],
            }
        )
    if not rows:
        raise RuntimeError(f"{exp_dir} 没有评分文件")
    deltas = [r["delta_psnr"] for r in rows]
    summary = {
        "count": len(rows),
        "psnr_baseline": sum(r["psnr_baseline"] for r in rows) / len(rows),
        "psnr_combo": sum(r["psnr_combo"] for r in rows) / len(rows),
        "delta_psnr": sum(deltas) / len(deltas),
        "delta_ssim": sum(r["delta_ssim"] for r in rows) / len(rows),
        "wins": sum(1 for d in deltas if d > 0),
        "degraded": sum(1 for d in deltas if d < 0),
        "min_delta": min(deltas),
        "max_delta": max(deltas),
        "rows": rows,
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        cols = list(rows[0])
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--order", choices=("wave_simple", "simple_wave"), default="wave_simple")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "run")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("本实验需要 CUDA")

    cfg = json.loads(SOURCE.read_text(encoding="utf-8"))
    cfg["experiment"].update(
        seed=args.seed,
        name=f"combo-modules-{args.order}-{args.seed}",
        purpose="第三轮模块筛选的后续：把方向梯度、小波与 SimpleGate 同时插入，检验是否有组合增益",
    )
    cfg["arch"] = {"variant": "combo", "order": args.order}

    folder = args.out / str(args.seed) / "combo"
    config = folder / "config.json"
    if folder.exists():
        if json.loads(config.read_text(encoding="utf-8")) != cfg:
            raise RuntimeError(f"已有配置不同，请换 --out：{folder}")
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        if state.get("status") == "completed":
            print(f"已完成，直接评分：{folder}", flush=True)
        else:
            print(f"继续未完成实验：{folder}", flush=True)
    else:
        folder.mkdir(parents=True)
        save_json(config, cfg)

    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    print(f"组合：direction(conv2) + {args.order}(conv4)", flush=True)
    status = ComboRunner(cfg, folder, resume=True).run()
    if status != "completed":
        raise SystemExit(f"{folder}: {status}")

    here = Path(__file__).resolve().parent
    summary = score(folder, BASELINE, here / "per_image.csv", here / "summary.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
