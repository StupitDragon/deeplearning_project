# 课程论文写作规划（CVPR 2027 LaTeX 模板）

## 0. 目标与定位

- 目标：用 `author-kit-CVPR2027-v1-latex` 写一篇 **6–8 页英文课程论文**（CVPR 双栏格式）。
- 定位：**零样本去噪的即插即用增强的实证研究**，不是“新 SOTA 去噪算法”。
- 核心叙事：ZS-HPD 的单次训练存在方差、裁幅偏差和泊松信号依赖问题；我们研究同图共识、高频增益、H5 裁幅校正、泊松拆分四个轻量增强，并在两个数据集、六个噪声档上系统验证。
- 关键概念：H5 只适用于裁幅高斯，泊松拆分只适用于泊松计数，因此不存在一个合法的“三项全开”单一方法；论文应写成 **两条噪声特定的最大合法组合**：
  - 高斯：K=3 同图共识 + 高频增益 + H5；
  - 泊松：泊松计数拆分 + K=3 同图共识 + 高频增益。

### 建议题目

- 英文：**Plug-and-Play Enhancements for Zero-Shot Image Denoising: An Empirical Study**
- 备选：**Beyond a Single Run: Consensus, Clipping Correction, and Poisson Splitting for Zero-Shot Denoising**
- 中文：**零样本图像去噪的即插即用增强：一项实证研究**

### 三条贡献（写入 Introduction）

1. 在 Kodak24 和 McMaster18 上系统验证“同图 K=3 共识 + 高频增益 + H5 裁幅校正”的高斯组合收益。
2. 验证“泊松计数拆分 + 同图共识 + 高频增益”在 λ=10/25/50 的收益，并说明三项创新不能同时套在同一个噪声模型上。
3. 给出跨数据集、跨噪声档的趋势、消融和统计显著性，形成可复现的实验协议。

## 1. 原论文结构与本论文映射

| 原论文章节 | 本论文对应 | 页数预算 | 关键内容 |
|---|---|---:|---|
| Abstract | Abstract | 0.2 | 问题、方法、两数据集六档结果、结论 |
| 1 Introduction | 1 Introduction | 0.9 | 零样本去噪动机、ZS-HPD、三个增强、贡献 |
| 2 Related Work | 2 Related Work | 0.7 | 监督/自监督/零样本；ZS-HPD；共识、裁幅噪声、泊松去噪 |
| 3 Method（Sd/Sr/SWL） | 3 Method（ZS-HPD + 四个增强） | 2.0 | 3.1 预备；3.2 共识；3.3 高频增益；3.4 H5；3.5 泊松拆分；3.6 算法与复杂度 |
| 4 Experiments | 4 Experiments | 3.2 | 协议、主结果、跨数据集、消融、统计、限制 |
| 5 Conclusion | 5 Conclusion | 0.2 | 总结与未来工作 |
| References | References | 1.0+ | 不计入页数 |

## 2. 章节写作要点

### Abstract（150–200 词）

按“问题 → 方法 → 实验 → 结果 → 限制”五句写：

1. 零样本去噪只依赖单张噪声图，ZS-HPD 在性能与开销之间取得了较好平衡。
2. 但单次训练有方差，裁幅高斯有均值偏差，泊松噪声有信号依赖。
3. 我们研究同图 K=3 共识、高频增益、H5 裁幅校正和泊松拆分四个即插即用增强。
4. 在 Kodak24 + McMaster18、六个噪声档上，所有 12 组均为正增益，全图胜出；高斯最高 +2.77 dB，泊松最高 +1.12 dB。
5. 消融说明 K=3 是膝点、g=1.05 接近最优；真实噪声和 SOTA 对比留作未来工作。

### 1 Introduction（约 0.9 页，5 段）

1. 零样本去噪的应用价值：无干净训练集、单图部署。
2. ZS-HPD 的贡献与局限：Sd/Sr/SWL 很强，但仍是单次训练；裁幅高斯和泊松计数有额外偏差。
3. 我们的观察：同图多次训练的共识可以降方差；高频增益恢复细节；H5 校正裁幅偏差；泊松拆分把信号依赖转成独立计数。
4. 关键限制：H5 与泊松拆分互斥，不能三项全开；因此研究两条合法组合。
5. 贡献列表 + 结果预览（两个数据集、12 组全正、统计显著）。

### 2 Related Work（约 0.7 页，3 小节）

- 2.1 Supervised and self-supervised denoising：DnCNN、FFDNet、Noise2Noise、Noise2Void、Self2Self，简要一段。
- 2.2 Zero-shot denoising：BM3D、DIP、ZS-N2N、ZS-N2M、Pixel2Pixel、MASH、ZS-HPD；重点说明 ZS-HPD 的 Sd/Sr/SWL。
- 2.3 Consensus, clipping correction, and Poisson denoising：同图集成/共识、裁幅高斯偏差、泊松计数拆分；说明本文与这些工作的关系。

### 3 Method（约 2 页）

#### 3.1 Preliminaries

- 记噪声图 $y$，干净图 $x$，网络 $F_\theta$。
- ZS-HPD 用 Sd/Sr 生成伪样本，用 SWL 训练 1500 步；单次输出 $\hat{x}=F_\theta(y)$。
- 说明本文只改训练/输出组合，不改网络结构、Sd/Sr、SWL。

#### 3.2 Same-noise K=3 consensus

- 同一张噪声图 $y$，用 3 个不同训练种子得到 $\hat{x}_1,\hat{x}_2,\hat{x}_3$。
- 共识：$\bar{x}=\frac{1}{3}\sum_{k=1}^3 \hat{x}_k$。
- 解释：不改变噪声实例，只降低初始化和训练随机流带来的方差；推理成本仍是一次前向。

#### 3.3 High-frequency gain

- 高斯高通 $H(\cdot)$，增益 $g=1.05$：
  $\tilde{x}=\mathrm{clip}(\bar{x}+(g-1)H(\bar{x}),0,1)$。
- 说明 $g$ 由 σ=50 的扫描确定，σ=10/25/50 均保持同一 $g$，避免按测试集调参。

#### 3.4 H5 clipped-Gaussian correction

- 裁幅模型：$y=\mathrm{clip}(x+n,0,1)$，$n\sim\mathcal{N}(0,\sigma^2)$。
- 观测均值：$m_\sigma(a)=\mathbb{E}[\mathrm{clip}(a+n,0,1)]$，单调，可数值求逆。
- H5：$\hat{x}=m_\sigma^{-1}(\tilde{x})$，用 LUT + `np.interp` 实现。
- 说明 H5 只对裁幅高斯有定义，不能接泊松。

#### 3.5 Poisson count splitting

- 泊松观测：$y\sim\mathrm{Poisson}(\lambda x)/\lambda$，计数 $K=\lambda y$。
- 拆分：$K_1\sim\mathrm{Binomial}(K,0.5)$，$K_2=K-K_1$；$y_1=K_1/(\lambda p)$，$y_2=K_2/(\lambda(1-p))$，$p=0.5$。
- 用 $(y_1,y_2)$ 作为 ZS-HPD 的训练对；3 个拆分种子取共识，再做高频增益。
- 说明拆分只对泊松计数有定义，不能接 H5。

#### 3.6 Algorithm and complexity

- Algorithm 1：Gaussian combo（3 次训练 + 共识 + gain + H5）。
- Algorithm 2：Poisson combo（3 次拆分训练 + 共识 + gain）。
- 复杂度：训练约 3×；推理与单模型相同；H5 是 O(1) LUT；参数量 126K。

### 4 Experiments（约 3.2 页）

#### 4.1 Protocol

- 数据集：Kodak24（24 图）、McMaster18（18 图），RGB 中心裁 256×256。
- 噪声：高斯 σ=10/25/50；泊松 λ=10/25/50。
- 基线：同一代码/同一噪声实例的 ZS-HPD 单次输出；不使用原论文表格数字作为直接基线。
- 指标：PSNR、SSIM、逐图增益、胜图数、中位数、按图 bootstrap 95% CI、配对置换检验、Cohen's dz。
- 训练量：324 次正式训练；252 条逐图记录；12 组汇总。

#### 4.2 Main results

- Table 1：Kodak24 六档（baseline/combo PSNR、ΔPSNR、SSIM、ΔSSIM、wins、95% CI）。
- Table 2：McMaster18 六档（同上）。
- 文字：12 组全部正增益；Kodak 24/24、McMaster 18/18 全胜；SSIM 少数例外。

#### 4.3 Cross-dataset analysis

- Table 3：Kodak Δ vs McMaster Δ，按档位给差值和比值。
- Fig. 2：增益 vs 噪声档（两个 panel：Gaussian、Poisson；两条线：Kodak、McMaster）。
- 解释：
  - 高斯增益随 σ 上升；McMaster g25/g50 约为 Kodak 的 2.7–3.0 倍，H5 对高动态/裁幅图像更敏感。
  - 泊松增益随 λ 上升；McMaster 约为 Kodak 的 0.62–0.69 倍。
  - 同噪声族内趋势高度一致（高斯 r=0.958，泊松 r=0.990）。

#### 4.4 Ablations

- Table 4：K=1/2/3/5；g=1.00/1.02/1.05/1.08；H5 on/off；顺序消融。
- Table 5：泊松拆分单次、K=3 共识、+HF；λ=10/25/50。
- 关键读数：K=3 膝点；K=5 只再 +0.049 dB；g=1.05 的 X+H5 最高；H5 在高 σ 贡献最大；泊松共识是拆分后的主要增益。

#### 4.5 Statistical analysis

- 12 组配对置换检验 p<1e-4；Cohen's dz 0.95–1.74；95% CI 下界全部 >0。
- 最小逐图增益仍为正（Kodak 最低 +0.0677，McMaster 最低 +0.0353）。
- 离群图：kodim20、kodim18、McM15、McM08；同时报告均值、中位数和去离群图结果。

#### 4.6 Limitations

- 每图每档只有一个噪声实例；3 个训练种子共享同一噪声。
- 只有 256×256 中心裁幅，没有全分辨率/分块推理。
- 没有 SOTA 同条件对比、真实噪声（PolyU/SIDD/FMD）、Sd/Sr/损失/M 消融。
- seedB 换种子预设已准备但未运行。

### 5 Conclusion

- 总结：两条合法组合在两个数据集、六档上稳定正增益；K=3/g=1.05/H5/泊松共识各有贡献。
- 未来：SOTA 对比、真实噪声、全分辨率、多噪声实例、seedB。

## 3. 图表清单

| 编号 | 类型 | 内容 | 数据来源 | 状态 |
|---|---|---|---|---|
| Fig. 1 | 方法图 | ZS-HPD + 四个增强的流程图；标出高斯/泊松两条路径 | 手绘/TikZ | 待做 |
| Fig. 2 | 折线图 | 增益 vs 噪声档；Gaussian/Poisson 两个 panel | `results/matrix.csv` | 待生成 |
| Fig. 3 | 箱线/小提琴 | 12 组逐图 ΔPSNR 分布 | `results/per_image.csv` | 待生成 |
| Fig. 4 | 定性图 | 噪声 / 基线 / 组合 / GT，2 个例子 | `web/assets/gaussian`、`web/assets/poisson` | 资产已有 |
| Table 1 | 主表 | Kodak24 六档 | `results/matrix.csv` | 已有数据 |
| Table 2 | 主表 | McMaster18 六档 | `results/matrix.csv` | 已有数据 |
| Table 3 | 对比表 | 两数据集 ΔPSNR 差值/比值 | `results/matrix.csv` | 已有数据 |
| Table 4 | 消融 | K、g、H5、顺序 | `gaussian_ablation/`、`sigma_sweep/` | 已有数据 |
| Table 5 | 消融 | 泊松拆分/共识/HF | `lambda_sweep/` | 已有数据 |
| Table 6 | 效率 | 参数量、训练耗时、显存 | 日志/`state.json` | 待整理 |
| Appendix | 覆盖表 | 原论文 13 类实验 vs 本工作 | `PAPER_COMPARISON.md` | 已有 |

## 4. LaTeX 模板改造

### 4.1 主文件

当前 `main.tex` 还是模板示例：

```latex
\input{sec/0_abstract}
\input{sec/1_intro}
\input{sec/2_formatting}
\input{sec/3_finalcopy}
```

改成：

```latex
\input{sec/0_abstract}
\input{sec/1_intro}
\input{sec/2_related}
\input{sec/3_method}
\input{sec/4_experiments}
\input{sec/5_conclusion}
```

- 更新 `\title{}`、`\author{}`、`\confName`/`\confYear`。
- 课程论文如果不要求双盲，把 `\usepackage[review]{cvpr}` 改成 `\usepackage[pagenumbers]{cvpr}`；如果要求匿名评审，保留 `review`。

### 4.2 宏包

`cvpr.sty` 已加载 `graphicx`、`amsmath`、`amssymb`、`booktabs`、`subcaption`、`natbib`、`cleveref`。只需在 `preamble.tex` 补：

```latex
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{multirow}
\usepackage{makecell}
% 可选：\usepackage{siunitx}
```

不要重复 `\usepackage{booktabs}`/`graphicx`，避免 option clash。

### 4.3 章节文件

建议新建：

```text
sec/0_abstract.tex
sec/1_intro.tex
sec/2_related.tex
sec/3_method.tex
sec/4_experiments.tex
sec/5_conclusion.tex
sec/X_suppl.tex      % 可选：覆盖表、额外消融
figures/pipeline.pdf
figures/gain_vs_level.pdf
figures/per_image_delta.pdf
figures/qualitative.pdf
```

### 4.4 参考文献

`main.bib` 目前是模板占位符，需要替换为真实条目。至少包含：

- ZS-HPD（原论文）
- Noise2Noise、Self2Self、ZS-N2N、ZS-N2M、Pixel2Pixel、MASH
- BM3D、DIP、DnCNN、FFDNet、Noise2Void、NB2NB
- 泊松去噪/计数拆分相关文献（如 Poisson2Sparse，若使用）

注意：H5 是本文内部名称；如果它不是已发表方法，应在方法节自行推导裁幅模型，不要写成“引用 H5”。

### 4.5 编译

当前机器未检测到 `pdflatex`/`latexmk`/`xelatex`。可选：

- 直接用 Overleaf 上传模板目录；
- 或安装 TeX Live / MiKTeX 后运行 `latexmk -pdf main.tex`。

## 5. 写作顺序与时间

| 阶段 | 工作 | 产出 | 预计 |
|---|---|---|---|
| D1 | 冻结数字；生成 Fig. 2/3；挑 Fig. 4 样例；建表骨架 | 图表初稿 | 1 天 |
| D2 | 写 Method 3.1–3.6；Algorithm 1/2；符号表 | 方法节约 2 页 | 1 天 |
| D3 | 写 Experiments 4.1–4.3；两张主表 + 跨数据集分析 | 实验主结果 | 1 天 |
| D4 | 写 4.4–4.6；消融、统计、限制 | 实验完整 | 1 天 |
| D5 | 写 Introduction + Related Work | 前两节 | 1 天 |
| D6 | Abstract + Conclusion + 参考文献 + 润色 | 完整初稿 | 1 天 |
| D7 | 编译、页数、图表位置、内部审阅 | 投稿版 PDF | 0.5–1 天 |

## 6. 主张-证据映射

| 主张 | 证据 | 位置 |
|---|---|---|
| 12 组全部正增益 | `matrix.csv` 12 行 | Table 1/2 |
| 两数据集全图胜出 | `per_image.csv` 252 条 | Table 1/2 |
| 高斯增益随 σ 上升 | 6 个高斯组 | Fig. 2(a) |
| 泊松增益随 λ 上升 | 6 个泊松组 | Fig. 2(b) |
| 跨数据集趋势一致 | 高斯 r=0.958、泊松 r=0.990 | Table 3 / Fig. 2 |
| K=3 是膝点 | K=1/2/3/5 消融 | Table 4 |
| g=1.05 接近最优 | g 扫描 | Table 4 |
| H5 在高 σ 贡献最大 | σ 扫描 | Table 4 |
| 泊松共识是主要增益 | λ 扫描 | Table 5 |
| 统计显著 | p<1e-4、dz 0.95–1.74 | Table 1/2 或独立表 |

## 7. 风险与写作边界

- 不要写“SOTA”“全面超过现有方法”：没有同条件重跑基线。
- 不要写“真实噪声有效”：PolyU/SIDD/FMD 未跑。
- 不要写“全分辨率有效”：只有 256×256 中心裁幅。
- 不要写“跨噪声实例稳定”：每图只有一个噪声实例；seedB 未跑。
- 不要直接把原论文 Table 1/2 的 ZS-HPD 数字当基线；用我们同代码、同噪声的 baseline。
- 如果课程要求“新方法”，把贡献写成“系统化组合 + 实证发现”，不要硬造新网络。

## 8. 交付检查清单

- [ ] 题目、作者、单位、课程信息
- [ ] Abstract 150–200 词
- [ ] 1 Introduction 5 段 + 贡献列表
- [ ] 2 Related Work 3 小节
- [ ] 3 Method 3.1–3.6 + Algorithm 1/2
- [ ] 4 Experiments 4.1–4.6
- [ ] Table 1/2/3/4/5 + Fig. 1/2/3/4
- [ ] 参考文献 ≥ 15 条，格式统一
- [ ] 页数 ≤ 8 页（不含参考文献）
- [ ] 所有数字与 `matrix.csv`/`per_image.csv` 一致
- [ ] 限制与未来工作写清楚
- [ ] PDF 编译通过，图表不越界

## 9. 立即下一步

1. 确认论文语言（默认英文）、页数（默认 8 页）和是否双盲。
2. 生成 Fig. 2/3（可直接从 `matrix.csv`/`per_image.csv` 画）。
3. 建 `sec/` 六个空文件，改 `main.tex` 的 `\input` 和标题。
4. 先写 Method 和 Experiments，最后写 Introduction/Related Work。
