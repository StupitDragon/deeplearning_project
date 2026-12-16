"""ZS-HPD 单模块配对实验，在独立目录记录基线、浮点预测和输入校验值。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

PAPER = Path(__file__).resolve().parents[1] / "papers" / "ZS-HPD"
SOURCE = PAPER / "experiments" / "zs-hpd-20261130-161805-99ef" / "config.json"
DEFAULT_OUT = PAPER / "reports" / "_module_screen_20261212"
VARIANTS = ("baseline", "wave", "simplegate", "direction", "dynamic", "neighbors")
sys.path.insert(0, str(PAPER / "reproduction"))

from engine import ExperimentRunner  # noqa: E402


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


class PairedRunner(ExperimentRunner):
    def _prepare_bank(self, noisy, idx, name):
        bank = super()._prepare_bank(noisy, idx, name)
        self.stem = Path(name).stem
        self.audit = {"noisy": digest(noisy), "bank": digest(bank)}
        return bank

    def _make_optimizer(self, net):
        self.audit["initial_cnn"] = digest(*getattr(net, "backbone", net).parameters())
        return super()._make_optimizer(net)

    def _evaluate(self, net, noisy, clean):
        psnr, ssim, pred = super()._evaluate(net, noisy, clean)
        self.audit.update(clean=digest(clean), final_rng=digest(torch.cuda.get_rng_state()))
        variant = self.cfg["arch"]["variant"]
        if variant != "baseline":
            base = self.exp_dir.parent / "baseline" / (self.stem + ".json")
            ref = json.loads(base.read_text(encoding="utf-8"))
            if ref["paired"] != self.audit:
                raise RuntimeError(f"{self.stem} 输入、初值或随机数流不一致")
        torch.save({"clean": clean.cpu(), "prediction": pred.cpu()},
                   self.out_dir / (self.stem + ".pt"))
        save_json(self.exp_dir / (self.stem + ".json"), {
            "paired": self.audit, "psnr": psnr, "ssim": ssim,
            "prediction": digest(pred),
            "scale": net.block.alpha.tanh().item() if variant != "baseline" else None,
        })
        return psnr, ssim, pred

    def stream(self, kind, message):
        if kind != "ckpt":
            super().stream(kind, message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("本实验需要 CUDA")
    print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
    for variant in args.variants:
        cfg = json.loads(SOURCE.read_text(encoding="utf-8"))
        cfg["experiment"].update(seed=args.seed, name=f"module-{variant}-{args.seed}",
                                 purpose="固定噪图、像素库及主干初值，验证单模块效果")
        cfg["arch"] = {"variant": variant}
        folder = args.out / str(args.seed) / variant
        config = folder / "config.json"
        if folder.exists():
            if json.loads(config.read_text(encoding="utf-8")) != cfg:
                raise RuntimeError(f"已有配置不同，请指定新的 --out 目录：{folder}")
            if (folder / "state.json").exists():
                state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
                if state.get("status") == "completed":
                    print(f"跳过已完成实验 {folder}")
                    continue
        else:
            folder.mkdir(parents=True)
            save_json(config, cfg)
        print(f"开始 {variant} seed={args.seed}", flush=True)
        status = PairedRunner(cfg, folder, resume=True).run()
        if status != "completed":
            raise SystemExit(f"{folder}: {status}")


if __name__ == "__main__":
    main()
