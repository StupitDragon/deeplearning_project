# 泊松计数拆分监督：代码与实验结果

定位：**已知参数条件下的对照实验**（不是满足"只拿带噪图"要求的主改进）。
数据：Kodak24，中心裁 256×256，单一 3 seeds。

## 方法
保留局部下采样跨损失；把全局空间库对替换为**同坐标泊松计数拆分**：
    K = round(y * lambda)              # 整数计数
    K1 ~ Binomial(K, 0.5), K2 = K - K1
    y1 = 2*K1/lambda,  y2 = 2*K2/lambda
每步重新拆分。给定强度、对采样与拆分共同取期望时两半独立；固定观测反复拆分不产生新的独立观测。

## 结果（每图先平均 3 seed 的 MSE，再算相对降幅；图像级 95% CI）
| lambda | orig PSNR | split PSNR | dPSNR | MSE 降幅 | 95% CI | 改善/退化 |
|---|---|---|---|---|---|---|
| 10 | 26.7692 | 26.9814 | +0.2122 | 4.41% | [1.71%, 7.12%] | 22/24, 2 退化 |
| 25 | 28.7383 | 29.2378 | +0.4995 | 10.45% | [7.15%, 13.76%] | 24/24, 0 退化 |
| 50 | 29.9755 | 30.7803 | +0.8047 | 16.05% | [11.42%, 20.68%] | 24/24, 0 退化 |
收益随 lambda 增大而增加；lambda=10 未达 10% 目标。机制解释（拆分加重单份噪声）**未经验证**。

## 目录
- code/       本次使用的脚本
- results/    results.json、运行日志、config
- figures/    汇总图与 lambda=25 逐图图
- preds_lam10/ preds_lam50/  每行 4 个文件：<image>_s<seed>_<arm>_{pred,gt,noisy,w}.npy/.pt
  注：gt/noisy 可由 data/kodim*.png + 相同噪声种子重建；w = 最终权重。
- lambda=25 未保存预测（该轮未加 --save），只有 results.json 与日志。

## 复现
python3 -u run_poisson_split.py --lam 25 --seeds 0,1,2 --arms orig,pois_split --save --out psplit_lam25
