"""便携包环境检查：不改文件，只读。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_dir(path: Path, pattern: str, expected: int):
    files = sorted(path.glob(pattern))
    ok = len(files) == expected
    print(f"[{'OK' if ok else 'FAIL'}] {path.relative_to(ROOT)}: {len(files)}/{expected} {pattern}")
    return ok


def main():
    print(f"bundle: {ROOT}")
    ok = True
    ok &= (ROOT / "code/tools/run_consensus_full.py").exists()
    ok &= (ROOT / "code/papers/ZS-HPD/upstream/model.py").exists()
    ok &= (ROOT / "code/papers/ZS-HPD/reproduction/engine.py").exists()
    ok &= check_dir(ROOT / "data/kodak24", "*.png", 24)
    ok &= check_dir(ROOT / "noise/gaussian_s50/noise_cache", "*.pt", 24)
    for lam in (50, 25, 10):
        ok &= check_dir(ROOT / f"noise/poisson/lam{lam}/meta", "*_gt.npy", 24)
        ok &= check_dir(ROOT / f"noise/poisson/lam{lam}/meta", "*_noisy.npy", 24)

    try:
        import torch
        print(f"[OK] torch {torch.__version__}")
        print(f"[OK] cuda available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[OK] gpu {torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)}")
            print(f"[OK] vram {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[FAIL] torch/cuda: {exc}")

    expected = json.loads((Path(__file__).parent / "expected.json").read_text(encoding="utf-8"))
    print("\nexpected smoke:")
    print(json.dumps(expected, ensure_ascii=False, indent=2))
    print("\nRESULT:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
