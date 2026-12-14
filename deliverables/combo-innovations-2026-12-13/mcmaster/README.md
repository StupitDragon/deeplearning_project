# McMaster18 补跑交接

在 E:/Paper 根目录运行。使用项目现有 .venv-zshpd、McMaster18 原图和本机已完成的 σ=25 缓存。仅复制 Git 仓库会缺原图、噪声和预测。不要改写 Kodak24、_mcmaster_full 或其他任务的目录。

## 推荐执行

```powershell
Set-Location -LiteralPath E:/Paper
$py = "./.venv-zshpd/Scripts/python.exe"
$d = "deliverables/combo-innovations-2026-12-13/mcmaster"
& $py -X utf8 -B -u "$d/run_matrix.py" all
```

仅开一个进程。all 顺序执行预检、单图试跑、试跑评分、五档正式训练、最终汇总。任一环节失败即停止。若仅需检查环境及已有结果，将 all 换成 check。省略模式也只预检。

- 预检验证 CUDA、原图列表、训练步数、Kodak 六档 CSV 和 McMaster σ=25 的三组历史输出，参考增益为 +1.2266 dB。
- 单图试跑使用 McM01 的 g10 和 p10，共 7 次完整的 1500 步训练。输出在 run/smoke，不纳入正式结果。
- 正式训练在 run/full，g10、g50 各 18×3 次，p10、p25、p50 各 18×4 次，共 324 次。g25 复用 papers/ZS-HPD/reports/_mcmaster_full 的 54 份预测与 noise_cache。禁止用不同噪声实例做共识。
- 中断后重跑 all，复用已完成的高斯图片和泊松预测，未完成部分从该图或该次训练重新开始。原图、配置、状态或文件不一致会报错。先核对具体错误，不要通过删除旧结果继续。
- 如果分段跑，按下表替换上面的最后一行。手动运行 run 不会自动试跑或汇总。

| 目的 | PowerShell |
| --- | --- |
| 单图训练 | `& $py -X utf8 -B -u "$d/run_matrix.py" smoke` |
| 单图评分 | `& $py -X utf8 -B -u "$d/evaluate_matrix.py" smoke` |
| 只跑两档高斯 | `& $py -X utf8 -B -u "$d/run_matrix.py" run --jobs g10 g50` |
| 只跑三档泊松 | `& $py -X utf8 -B -u "$d/run_matrix.py" run --jobs p10 p25 p50` |
| 全部完成后重新评分 | `& $py -X utf8 -B -u "$d/evaluate_matrix.py" full` |

## 协议与验收

- RGB 中心裁剪 256×256，K=3，g=1.05。每张图每档只有一个噪声实例。各档独立运行，任何负增益都要保留。
- 高斯沿用 tools/run_consensus_full.py，种子 1234、2345、3456，使用 8 位 PNG。基线是三次单跑指标平均，组合按 sigma_sweep 逐次高频补偿、H5 逆映射再平均。与五次单跑的消融基线分开。
- 泊松沿用 lambda_sweep/run_lambda_sweep.py 的 train。固定每张图的噪声种子为 1 到 18，使用 float32。基线为同图 orig 的 s0，组合为三次拆分预测平均后做高频补偿。λ=10 也保持 g=1.05，避免按测试结果选参数。
- 正式评分从 Kodak 已归档逐图 CSV 读取六档，λ=50 只取同图 per_image_poisson_consensus.csv。McMaster 从预测计算。results/per_image.csv 应有 252 条数据记录（144+108），results/matrix.csv 应有 12 条数据记录。CSV 含表头，数据行分别为 252 和 12。检查单图 PSNR/SSIM、增益、胜图数、中位数和按图重采样的 95% PSNR 增益置信区间。
- 更新 TODO.md，记录实际完成情况。只归档正式结果与任务文档。run/ 已忽略，保留本地预测以供复查。

## 换种子预设（已准备，默认不运行）

`run_matrix.py` 和 `evaluate_matrix.py` 支持 `--preset`，默认 `main` 保持原口径不变。`seedB` 用于估计训练种子方差，保持每张图同一噪声实例，只换训练种子：

- 高斯：4567、5678、6789；
- 泊松：orig=3，split=3、4、5；
- 输出：`run/seedB/` 与 `results/seedB/`，不覆盖 `run/full` 和 `results/`。

```powershell
& $py -X utf8 -B -u "$d/run_matrix.py" run --preset seedB --jobs g10 g25 g50 p10 p25 p50
& $py -X utf8 -B -u "$d/evaluate_matrix.py" full --preset seedB
```
