# Poisson 实验包分析 TODO

- [x] 解压 `members/poisson_package.tar.gz` 到 `members/pkg_poisson`
- [x] 盘点目录、文件数、体积、缺失依赖
- [x] 从 `results/*.json` 独立重算三档 λ 的 PSNR/SSIM/MSE 降幅
- [x] 逐组复核 λ=10/50 的 288 组预测与 JSON 指标
- [x] 核对两臂 `gt`/`noisy` 哈希与预测唯一性
- [x] 用项目虚拟环境做单图复现（kodim01，λ=50，seed 0）
- [x] 核对 4 张图表与重算结果
- [x] 检查 README 与日志的口径差异，定位 PAIRED 统计 bug
- [x] 计算 bootstrap/t 区间、逐图分布、难度相关性
- [x] 输出中文分析报告与逐图 CSV
- [x] 清理本次单图复现临时目录

## 验证记录

- 解压：`tar.exe` 退出码 0，788.8 MB，1,164 个文件。
- 指标：三档 λ 的均值与 README 一致；bootstrap 95% CI 分别为 [+1.74,+7.07]%、[+7.50,+14.01]%、[+11.75,+20.90]%。
- 预测：288 组全部对上，MSE 偏差 < 1e-7，PSNR 偏差 < 1e-4 dB。
- 单图复现：orig 27.3944 vs 27.3752；split 28.3752 vs 28.3022（CUDA 非确定性范围内）。
- 关键问题：脚本 PAIRED 字典按 `image` 覆盖 seeds，只保留 seed 2；日志的 CI 不是 README 的 3-seed 平均口径。

## 结论

λ=50 稳健；λ=25 均值略超 10% 但不稳健；λ=10 未达标。数据可信，方法学证据仍需补同坐标/损失尺度/固定拆分对照。
