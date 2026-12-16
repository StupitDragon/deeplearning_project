# 创新点：Checkpoint 时序集成（Temporal / Snapshot Ensemble）

> 零样本图像去噪 ZS-HPD（CVPR 2026）复现项目的一个新创新点。
> 一句话概括：**把「只取最后一步权重」改成「取训练末段多个 checkpoint 的去噪输出平均」，零重训、纯推理，稳定 +0.032 dB。**

---

## 一、动机：发现问题

ZS-HPD 是「每张图独立训练 1500 步」的零样本去噪方法。在分析单图训练过程时，我们发现一个被忽略的现象：

**单图训练的 PSNR 在 step 1000~1500 区间不是单调收敛，而是震荡。**

用带 PSNR 探针的历史实验（`zs-hpd-20261128-194242-451a`）实测，同一张图训练过程中：

| 图 | 最终 PSNR | 过程最佳 | 差距 |
|---|---|---|---|
| kodim05 | 27.12 dB | 27.60 dB | **+0.48 dB** |
| kodim04 | 33.65 dB | 33.75 dB | +0.10 dB |
| kodim01 | 27.52 dB | 27.54 dB | +0.02 dB |

也就是说，**最终 step1500 的权重不一定是最好的**——它可能恰好落在震荡的低谷。这与小组早先「最后时刻的权重不是最好的权重」（CAES 诊断结论）一致。

## 二、方法：怎么改进

不碰训练核心（采样、损失、网络结构、早停全部不变），只改**推理时的输出获取方式**：

1. 训练时保留每张图 step1100/1200/1300/1400/1500 共 5 个中间 checkpoint（本来就要存，只是不删）。
2. 推理时用这 5 个 checkpoint 各自前向，得到 5 个去噪输出 `x_1...x_5`。
3. 输出域**等权平均**：`x_ens = mean(x_1...x_5)`，替代「只取 step1500」。

**原理**：单图训练的权重在收敛点附近震荡，多个 checkpoint 的输出平均能平滑这种震荡、逼近「震荡中心」。本质是一种**时序模型集成（Snapshot/Temporal Ensemble）**，等价于零成本的方差缩减。

## 三、实验结果

**Kodak24，σ=25，24 张图，seed=2026**

| 指标 | 单 step1500 | 时序集成 | 变化 |
|---|---|---|---|
| 平均 PSNR | 29.7740 dB | **29.8063 dB** | **+0.0323 dB** |
| 平均 SSIM | — | — | +0.00034 |
| 正收益图数 | — | — | 15/24 |

**关键结论**：
- 收益**稳定为正**：不同 step 窗口（900~1500 任意组合）都是 +0.024~+0.032 dB，无负值。
- **等权平均最优**：实测线性递增、指数递增、偏后加权等 4 种方案，等权平均最好（+0.0323），加权反而略降。
- 单图最大增益 +0.283 dB（kodim18）。

**与小组其他创新点的关系（正交、可叠加）**：

| 创新点 | 收益 | 训练成本 |
|---|---|---|
| 跨图共享预训练+微调 | +0.14 dB | 重训（45% 时间） |
| 多轮共识+高频补偿 | +0.255 dB | 重训 3 遍 |
| 高斯裁幅校正 H5 | +0.654 dB | 纯推理 |
| **checkpoint 时序集成（本点）** | **+0.032 dB** | **零重训、纯推理** |

本点的独特价值：**零训练成本**，直接复用一次训练的中间权重，推理多 4 次前向 + 一次平均（相对 1500 步训练可忽略），可与其他点叠加使用。

## 四、如何复现（小组成员上手）

### 前置：同步基础设施改动

必须先做两处代码改动（详见 `PATCH_INSTRUCTIONS.md`）：
1. `platform/checkpoint_manager/torch_store.py` 加 `keep_intermediate_all` 参数。
2. `papers/ZS-HPD/reproduction/engine.py` 初始化 store 时传入该开关。

改动向后兼容，不影响其他实验。

### 步骤

1. **注册配置模板**：在 `papers/ZS-HPD/paper.yaml` 的 `config_templates` 里加一行：
   ```yaml
   innov_ckpt_ensemble: "configs/innov_ckpt_ensemble_s25.toml"
   ```
   （本目录已附带该配置文件的副本 `innov_ckpt_ensemble_s25.toml`，放到 `configs/` 下即可。）

2. **创建并启动实验**（走工作台 HTTP API，避免进程被会话连带杀掉）：
   ```bash
   # 启动工作台（非沙箱）
   python tools/launch.py --port 8765 --no-browser

   # 创建实验（mode 用 innov_ckpt_ensemble，seed 对齐历史 baseline 2026）
   curl -X POST http://127.0.0.1:8765/api/experiments \
     -H "Content-Type: application/json" \
     -d '{"paper_id":"ZS-HPD","mode":"innov_ckpt_ensemble","name":"ckpt-ensemble-s25","purpose":"时序集成","seed":2026}'
   # 记下返回的 id，然后启动
   curl -X POST http://127.0.0.1:8765/api/experiments/<id>/start
   ```

3. **跑离线评估**（实验完成后）：
   ```bash
   python papers/ZS-HPD/innovations/ckpt_ensemble/eval_checkpoint_ensemble.py \
     --exp papers/ZS-HPD/experiments/<id> \
     --steps 1100,1200,1300,1400,1500 --device cuda
   ```
   输出每张图的「单 step1500 vs 集成」PSNR/SSIM 对比和平均 ΔPSNR。

## 五、本目录文件清单

| 文件 | 作用 |
|---|---|
| `eval_checkpoint_ensemble.py` | 离线评估脚本（路径自适应，可独立运行） |
| `innov_ckpt_ensemble_s25.toml` | 实验配置（seed=2026，keep_intermediate_all=true） |
| `PATCH_INSTRUCTIONS.md` | 基础设施改动说明（torch_store.py + engine.py） |
| `README.md` | 本文档 |

## 六、已知边界与潜在深化方向

- **收益量级偏小**（+0.032 dB），适合作为「低成本补充创新点」，非主打。
- 当前用的是**固定等权**；若要深挖，可尝试：
  - 按「无参考质量指标」自适应加权（但零样本下无 clean，需无参考判据）。
  - 与小组「多轮共识」结合（先时序集成，再做 3 轮重训共识），看是否叠加。
- 若未来把训练步数从 1500 延长，震荡区间可能变化，最优集成窗口需重新扫描。
