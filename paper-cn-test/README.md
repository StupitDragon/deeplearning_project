# 中文论文初稿（测试文件夹）

这是 `paper-cn-test/`，用于先写中文内容，不改动 `author-kit-CVPR2027-v1-latex/` 原模板。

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

- 这是**内容初稿**，采用单栏中文排版，便于修改；最终投稿版再迁移到 CVPR 2027 双栏模板。
- 图表暂用占位框；后续可从 `deliverables/combo-innovations-2026-12-13/mcmaster/results/` 生成。
- 所有数字来自 `results/matrix.csv` 与 `results/per_image.csv`。
