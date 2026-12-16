# 便携实验包：换 GPU 复现

这个目录由 `prepare_portable.ps1` 组装成 `portable/bundle/`，包含：

- 必要代码：`papers/ZS-HPD/upstream`、`reproduction`、`platform`、`tools/run_consensus_full.py`；
- Kodak24 24 张原图；
- 固定的 Gaussian σ=50 noise cache；
- 固定的 Poisson λ=50/25/10 `meta`（gt + noisy）；
- 运行脚本、preflight、smoke、结果打包。

**关键：噪声张量随包一起复制，不在另一台机器重新生成。** 否则两台机器跑的不是同一张 noisy 图，只能算独立复现，不能配对。

## 在另一台电脑上

1. 复制整个 `bundle/` 过去。
2. 建虚拟环境，装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r code\requirements.txt
# 按新显卡的 CUDA 版本安装 torch/torchvision；不要盲目用 cu128
```

3. 检查：

```powershell
python portable\preflight.py
```

4. 先跑 smoke（1 张图）：

```powershell
powershell -ExecutionPolicy Bypass -File portable\run_smoke.ps1
```

预期：

- Gaussian kodim01 / seed1234：`24.7086 ± 0.10 dB`
- Poisson λ=50 / kodim01 / s0 split：`28.3859 ± 0.10 dB`

5. 如果 smoke 通过，再跑：

```powershell
powershell -ExecutionPolicy Bypass -File portable\run_gaussian.ps1
powershell -ExecutionPolicy Bypass -File portable\run_poisson.ps1
```

6. 打包回传：

```powershell
powershell -ExecutionPolicy Bypass -File portable\collect_results.ps1
```

## 注意

- 不同 GPU 不会逐位一致；允许 0.01–0.1 dB 差异。若 smoke 超过 0.10 dB 或方向翻转，先查：
  - 是否用了包内 noise cache（不是重新生成）；
  - torch/CUDA/cuDNN 版本；
  - 数据是不是同一版 Kodak24；
  - 代码是不是同一个 commit。
- 这台机器的结果仍是主线；另一台机器作为 **跨 GPU 复现**，结果写到独立目录，不要覆盖原结果。
- 显存：256² 单图训练，峰值约 0.2–0.5 GB；4 GB 以上显卡应能跑。全分辨率不在这个包内。
- 预期耗时（取决于 GPU）：Gaussian K=5 约 30–60 分钟；Poisson 三档 4 runs 约 1–2 小时。
