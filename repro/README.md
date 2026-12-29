# ZS-HPD 实验可视化

[下载界面源码和启动工具](https://github.com/StupitDragon/deeplearning_project/releases/download/zshpd-dashboard-v1/ZS-HPD-dashboard-source-v1.zip) · [版本说明与 SHA-256](https://github.com/StupitDragon/deeplearning_project/releases/tag/zshpd-dashboard-v1)

公开发行包只包含 Web 界面源码、启动和校验脚本及说明。历史实验结果、图像、数据集和模型权重单独保存在项目负责人的本机离线包中。查看页面无需安装 PyTorch 或 GPU 驱动。

## 在本机查看

1. 安装 Python 3.10 或更高版本，将压缩包完整解压到新目录。若持有本机完整包，直接解压该包即可查看历史结果。仅启动公开源码包时，各页会等待本机实验数据。
2. Windows 双击 `start_dashboard.cmd`。也可以在解压后包含 `monitor.py` 的目录执行下方命令。macOS 和 Linux 可使用 `python3`。

   ```sh
   python -X utf8 monitor.py --host 127.0.0.1 --port 8080 --open-browser
   ```

3. 打开 [http://127.0.0.1:8080/](http://127.0.0.1:8080/)，通过页顶导航切换实验。按 Ctrl+C 关闭服务。如果 8080 被占用，将命令中的端口换成 8081。不要直接双击 HTML 文件，页面需要本地数据接口。

| 页面 | 路径 | 本机完整包展示内容 |
| --- | --- | --- |
| 论文复现与对比 | `/` | Kodak24 的 24 张图，σ=25，论文指标、训练曲线和图像 |
| 置信度像素库 | `/innovation` | σ=25、50，固定库、无筛选更新和置信度更新，共 144 条逐图记录。保留原实验 ZIP 下载和断点续传 |
| 创新整合 | `/combo` | Kodak 与 McMaster 共 12 组、252 个样本，支持切换条件、预览、原始 PNG 和 CSV 下载 |
| 消融实验 | `/ablation` | 24 个分组，504 对已验证结果，含分组柱状图、差值图、CSV、SVG 和结果包 |

## 数据目录

训练和评测程序将结果写入与 `monitor.py` 同级的目录。使用自己的历史结果时，请逐项复制到一个新的工作副本中，保留目录层级。

| 路径 | 作用 |
| --- | --- |
| `runs/<实验名>/` | 复现和创新实验的 status.json、summary.json、metrics.jsonl、各分支记录和当前图像 |
| `downloads/ZS-HPD-innovation-v1.zip` | 创新页下载按钮读取的独立实验包 |
| `combo-results/` | 整合页的汇总、CSV 表格和 previews 子目录中的 PNG 与 WebP |
| `ablation-results/` | 消融页的汇总、CSV、SVG、results.zip 和已通过验证的标记 verified.done |
| `ablation-orig/progress.json` | 消融实验训练进度 |

## 校验与使用范围

在解压目录执行 `python verify_dashboard.py`，程序会按随包提供的 `SHA256SUMS` 核对文件。发行页提供公开源码包的 SHA-256。本机完整包使用独立的 `.zip.sha256` 校验文件。Windows 下可用 `Get-FileHash` 查看文件的校验值。

本机完整包记录实验完成时的状态。页面刷新时间反映本机读取数据的时间。图像用于查看，报告数值取自实验评分文件。完整包不包含训练虚拟环境、优化器中间检查点或整合实验的完整浮点输入。

如需监控新实验，请在单独的源码目录运行训练和 `monitor.py`，保留离线包以便核对历史结果。监控程序默认只监听本机。仅在受信网络中需要其他机器访问时才显式指定 `--host 0.0.0.0`。启用网络访问后，能连接到该端口的用户可以查看结果并下载已配置的文件。
