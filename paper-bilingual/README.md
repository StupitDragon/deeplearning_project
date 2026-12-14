# 中英文双语论文合集

最终合并 PDF：`build/paper-bilingual.pdf`

- 英文版：10 页（CVPR 2027 双栏模板，Letter，10pt）。
- 分隔页：1 页（Part II — Chinese Version）。
- 中文版：10 页（`ctexart` 双栏，Letter，10pt，Fandol 宋体）。
- 合计：21 页。

当前版本已按评审意见补入：ZS-HPD 频域诊断、偏差/方差分解、24 折 LOOCV、完整高斯 2³ 消融、训练次数统计、等预算负结果，以及 Foi 2009 / GR2R / ZS-HPD CVPR 2026 引用。

## 目录

```text
paper-bilingual/
  english/          # 英文主稿（CVPR 模板）
    main.tex
    cvpr.sty
    preamble.tex
    sec/
    figures/
    build/main.pdf
  chinese/          # 中文版
    main.tex
    sections/
    figures/
    build/main.pdf
  divider.tex       # Part II 分隔页
  build/
    divider.pdf
    paper-bilingual.pdf
```

## 本地编译（Tectonic / XeTeX）

英文：

```powershell
$env:TECTONIC_CACHE_DIR='E:\Paper\.tectonic-cache'
tectonic --outdir build -c minimal english/main.tex
```

中文：

```powershell
$env:TECTONIC_CACHE_DIR='E:\Paper\.tectonic-cache'
tectonic --outdir build -c minimal chinese/main.tex
```

分隔页：

```powershell
tectonic --outdir build -c minimal divider.tex
```

## Overleaf

- 英文版：上传 `english/` 中的 `main.tex`、`cvpr.sty`、`preamble.tex`、`sec/`、`figures/`；编译器可用 pdfLaTeX 或 XeLaTeX。
- 中文版：上传 `chinese/` 中的 `main.tex`、`sections/`、`figures/`；编译器必须选 **XeLaTeX**。
- 英文和中文是两个独立主文件；不要试图用同一个 Overleaf 项目同时编译两种字体体系，建议分成两个项目。

## 合并

```python
from PyPDF2 import PdfMerger
m = PdfMerger()
m.append("english/build/main.pdf")
m.append("build/divider.pdf")
m.append("chinese/build/main.pdf")
m.write("build/paper-bilingual.pdf")
m.close()
```

## 说明

- 英文版使用 CVPR 2027 模板；`[pagenumbers]` 选项保留页码，不显示 review 行号。
- 中文版按原论文版式调整：Letter、10pt、双栏、正文 10pt、章节 12/11pt、图表标题 9pt。
- Tectonic 在 Windows 上会对 OTF 字体名给出 `xdvipdfmx` 警告，但 PDF 中文渲染正常；Overleaf 的 XeLaTeX 不会有该路径问题。
