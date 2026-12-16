"""Checkpoint 时序集成离线评估脚本（创新方向：Temporal Ensemble / Snapshot Ensemble）。

动机（已用历史 PSNR 探针数据验证）：
  单图训练的 PSNR 在 step 1000~1500 区间不是单调收敛，而是震荡（如 kodim05：
  最终 27.12 dB，但 step 某处达 27.60 dB，差 +0.48 dB）。最终 checkpoint 可能恰好
  落在震荡低谷。把多个中间 checkpoint 的去噪输出做平均，可平滑震荡、逼近"震荡中心"，
  等价于零成本的时序模型集成。

用法（在仓库根目录或任意位置执行均可，脚本会自动定位 upstream 与数据集）：
  python papers/ZS-HPD/innovations/ckpt_ensemble/eval_checkpoint_ensemble.py \
      --exp papers/ZS-HPD/experiments/<实验目录> \
      --steps 1100,1200,1300,1400,1500 --device cuda

输出：
  每张图的「单 step1500 PSNR」 vs 「集成 PSNR」，以及 Kodak24 全集的平均 ΔPSNR/ΔSSIM。

前置条件：
  1. 实验目录里必须有中间 checkpoint（要求训练时配置 checkpoint.keep_intermediate_all = true，
     见本目录下 patch_torch_store.py 说明）。
  2. 数据集在 config.json 的 dataset.path 指定的位置。
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# 脚本位于 <repo>/papers/ZS-HPD/innovations/ckpt_ensemble/ 下，
# upstream 在 <repo>/papers/ZS-HPD/upstream/，即 ../../upstream。
HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent.parent                      # papers/ZS-HPD
UPSTREAM_DIR = PAPER_DIR / "upstream"
sys.path.insert(0, str(UPSTREAM_DIR))

import model as up_model   # noqa: E402  官方网络（network）
import utils as up_utils   # noqa: E402  官方 add_noise / ssim_torch


def _psnr(mse: float) -> float:
    return 10 * math.log10(1 / mse) if mse > 1e-10 else float("inf")


def load_image(path: Path, crop: int) -> torch.Tensor:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transforms.ToTensor()(img)
    t = transforms.CenterCrop(size=(crop, crop))(t)
    return t.unsqueeze(0)


def load_net(ckpt_path: Path, n_chan: int, device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = up_model.network(n_chan).to(device)
    net.load_state_dict(payload["model"])
    net.eval()
    return net


def denoise(net, noisy):
    with torch.no_grad():
        return torch.clamp(noisy - net(noisy), 0, 1)


def resolve_dataset_dir(exp: Path, cfg: dict) -> Path:
    """数据集路径优先用 config 里的 dataset.path；若为相对路径，相对仓库根解析。"""
    p = cfg["dataset"]["path"]
    dp = Path(p)
    if dp.is_absolute():
        return dp
    # 相对路径相对于仓库根：exp 在 <repo>/papers/ZS-HPD/experiments/<id>/
    repo_root = exp.parents[3]
    return repo_root / "papers" / "ZS-HPD" / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="实验目录绝对/相对路径")
    ap.add_argument("--steps", default="1100,1200,1300,1400,1500",
                    help="参与集成的 checkpoint step，逗号分隔")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()

    exp = Path(args.exp).resolve()
    ckpt_dir = exp / "checkpoints"
    cfg = json.load(open(exp / "config.json"))
    seed_base = int(cfg["experiment"]["seed"])
    dataset_dir = resolve_dataset_dir(exp, cfg)
    noise_type = cfg["noise"]["type"]
    noise_level = cfg["noise"]["level"]

    steps = [int(s) for s in args.steps.split(",")]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    imgs = [json.loads(l) for l in open(exp / "images.jsonl") if l.strip()]
    print(f"实验: {exp.name} | seed_base={seed_base} | 图数={len(imgs)} | 集成 steps={steps}")
    print(f"{'图':<12} {'单1500':>8} {'集成':>8} {'ΔPSNR':>8} {'ΔSSIM':>8}")
    print("-" * 52)

    sum_single, sum_ens, sum_dpsnr, sum_dssim = 0.0, 0.0, 0.0, 0.0
    n_ok = 0
    for rec in imgs:
        idx = rec["index"]
        name = rec["name"]
        img_path = dataset_dir / name
        if not img_path.exists():
            print(f"  [跳过] {name}: 数据集文件缺失")
            continue

        # 精确复现训练时的 clean / noisy（seed 规则与 engine.py 一致）
        torch.manual_seed(seed_base * 1000 + idx)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed_base * 1000 + idx)
        clean = load_image(img_path, args.crop).to(device)
        noisy = up_utils.add_noise(clean, noise_type, noise_level).to(device)

        outputs = {}
        for s in steps:
            ckpt = ckpt_dir / f"ckpt_img{idx:03d}_step{s:05d}.pt"
            if not ckpt.exists():
                print(f"  [警告] {name}: 缺少 {ckpt.name}，跳过该 step")
                continue
            net = load_net(ckpt, clean.shape[1], device)
            outputs[s] = denoise(net, noisy)

        if not outputs:
            continue

        single = outputs.get(1500, outputs[max(outputs)])
        ens = torch.stack(list(outputs.values())).mean(dim=0)

        psnr_single = _psnr(F.mse_loss(clean, single).item())
        psnr_ens = _psnr(F.mse_loss(clean, ens).item())
        ssim_single = up_utils.ssim_torch(clean, single).item()
        ssim_ens = up_utils.ssim_torch(clean, ens).item()
        dpsnr = psnr_ens - psnr_single
        dssim = ssim_ens - ssim_single

        sum_single += psnr_single
        sum_ens += psnr_ens
        sum_dpsnr += dpsnr
        sum_dssim += dssim
        n_ok += 1
        print(f"{name:<12} {psnr_single:>8.4f} {psnr_ens:>8.4f} {dpsnr:>+8.4f} {dssim:>+8.4f}")

    print("-" * 52)
    print(f"平均（{n_ok} 图）: 单1500={sum_single/n_ok:.4f} dB | 集成={sum_ens/n_ok:.4f} dB | "
          f"ΔPSNR={sum_dpsnr/n_ok:+.4f} dB | ΔSSIM={sum_dssim/n_ok:+.5f}")


if __name__ == "__main__":
    main()
