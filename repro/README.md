# ZS-HPD 实验可视化

[下载完整离线包 ZS-HPD-dashboard-v1.zip](https://github.com/StupitDragon/deeplearning_project/releases/download/zshpd-dashboard-v1/ZS-HPD-dashboard-v1.zip) · [版本说明与 SHA-256](https://github.com/StupitDragon/deeplearning_project/releases/tag/zshpd-dashboard-v1)

离线包保存了本次实验结束时的四个页面、曲线、图像、逐图数据和下载文件。打开页面只会读取已有结果，无需 GPU、PyTorch、云服务器或联网。仓库的 `repro/` 目录提供源码，GitHub 自动生成的 **Source code** 压缩包不包含完整实验数据。

## 在本机查看

1. 安装 Python 3.10 或更高版本，将完整离线包解压到新目录。
2. Windows 双击 `start_dashboard.cmd`。也可以在解压后的 `ZS-HPD-dashboard` 目录执行下方命令。macOS 和 Linux 可使用 `python3`。

   ```sh
   python -X utf8 monitor.py --host 127.0.0.1 --port 8080 --open-browser
   ```

3. 打开 [http://127.0.0.1:8080/](http://127.0.0.1:8080/)，通过页顶导航切换实验。按 Ctrl+C 关闭服务。如果 8080 被占用，将命令中的端口换成 8081。不要直接双击 HTML 文件，页面需要本地数据接口。

| 页面 | 路径 | 本次归档 |
| --- | --- | --- |
| 论文复现与对比 | `/` | Kodak24 的 24 张图，σ=25，论文指标、训练曲线和图像 |
| 置信度像素库 | `/innovation` | σ=25、50，固定库、无筛选更新和置信度更新，共 144 条逐图记录。保留原实验 ZIP 下载和断点续传 |
| 创新整合 | `/combo` | Kodak 与 McMaster 共 12 组、252 个样本，支持切换条件、预览、原始 PNG 和 CSV 下载 |
| 消融实验 | `/ablation` | 24 个分组，504 对已验证结果，含分组柱状图、差值图、CSV、SVG 和结果包 |

## 校验与使用范围

在解压目录执行 `python verify_dashboard.py`，程序会按 `SHA256SUMS` 逐一核对文件。发布页还提供整个离线包的 SHA-256。Windows 下可用 `Get-FileHash .\ZS-HPD-dashboard-v1.zip` 查看下载文件的校验值。

页面显示的是已完成的实验。页面刷新时间反映本机读取数据的时间。图像用于查看，报告数值取自实验评分文件。用于展示的 `runs/`、`combo-results/`、`ablation-results/` 和 `ablation-orig/progress.json` 随包提供。创新页可下载含最终权重和详细记录的独立实验包。

如需监控新实验，请在单独的源码目录运行训练和 `monitor.py`，保留离线包以便核对历史结果。监控程序默认只监听本机。仅在受信网络中需要其他机器访问时才显式指定 `--host 0.0.0.0`。本包不包含训练虚拟环境、优化器中间检查点或整合实验的完整浮点输入。
