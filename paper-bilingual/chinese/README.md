# 中文论文初稿（测试文件夹）

这是 `paper-cn-test/`，用于先写中文内容，不改动 `author-kit-CVPR2027-v1-latex/` 原模板。

版式已按原论文调整为：Letter 纸、10pt、双栏；正文 10pt、章节标题 12/11pt、图表标题 9pt；中文用 Fandol 宋体类衬线字体（Overleaf 的 XeLaTeX 环境自带）。

## 编译

本机当前未检测到 `xelatex`/`latexmk`。建议：

- 用 Overleaf 新建 XeLaTeX 项目，上传本文件夹；
- 或安装 TeX Live/MiKTeX 后运行：

```powershell
xelatex main.tex
xelatex main.tex
```

中文需要 XeLaTeX + `ctex`，不要用 pdfLaTeX。

## 结构

```text
paper-cn-test/
  main.tex
  sections/
    00_abstract.tex
    01_intro.tex
    02_related.tex
    03_method.tex
    04_experiments.tex
    05_conclusion.tex
    06_references.tex
```

## 说明

- 这是**中文双栏初稿**，版式接近 CVPR；最终投稿版再迁移到 CVPR 2027 官方模板。
- 图 1–4 已生成在 `figures/`；后续如调整版式，可用 `make_pipeline.py` 和 `make_figures.py` 重新生成。
- 所有数字来自 `results/matrix.csv` 与 `results/per_image.csv`。
