from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

ROWS = [
    ("group", "原论文核心实验（Table 1–7，Fig. 1/5/6/7/8）", None, None, None),
    ("高斯 σ=10/25/50，Kodak24+McMaster18 六档矩阵", 2, 2, "原 Table 1；本工作 252 条逐图记录"),
    ("泊松 λ=50/25/10，Kodak24+McMaster18 六档矩阵", 2, 2, "原 Table 2；本工作 252 条逐图记录"),
    ("与 10 个代表性方法同条件对比", 2, 1, "本工作只有 ZS-HPD 基线+组合，未重跑 BM3D/DnCNN/Self2Self 等"),
    ("真实噪声 PolyU / SIDD / FMD", 2, 0, "原 Table 3；本工作未下载、未跑"),
    ("Sd / Sr 采样器消融", 2, 0, "原 Table 4；本工作未做"),
    ("采样耗时对比", 2, 1, "本工作有训练耗时日志，未做采样器级对比"),
    ("计算效率：延迟 / 显存 / 参数量", 2, 1, "本工作有 126K 参数、约 178MB 训练显存，未测推理延迟对比"),
    ("损失消融 Spatial / Spectral α/β", 2, 0, "原 Table 7；本工作未做"),
    ("M 候选数扫描 256–4096", 2, 0, "原 Fig. 8；本工作未做"),
    ("伪样本空间相关性", 2, 0, "原 Fig. 5；本工作未做"),
    ("频谱可视化", 2, 0, "原 Fig. 6；本工作未做"),
    ("视觉对比 vs SOTA", 2, 1, "本工作有变体工作台，未做 vs SOTA 拼图"),
    ("性能-开销权衡", 2, 1, "本工作有参数/显存，未做完整 Fig. 1"),
    ("group", "本工作新增实验", None, None, None),
    ("K=1/2/3/5 共识消融", 0, 2, "Kodak24 σ=50；K=3 为膝点，K=5 +1.0054 dB"),
    ("g=1.00/1.02/1.05/1.08 扫描", 0, 2, "Kodak24 σ=50；g=1.05 的 X+H5 最高"),
    ("H5 σ=10/25/50 扫描", 0, 2, "Kodak24；+0.398/+0.455/+0.939 dB"),
    ("顺序消融（H5/gain 四种顺序）", 0, 2, "Kodak24 σ=50；顺序不敏感，差 <0.003 dB"),
    ("泊松拆分 + K=3 共识 + HF 扫描", 0, 2, "Kodak24 λ=10/25/50；+0.606/+0.835/+1.117 dB"),
    ("McMaster18 六档组合矩阵", 0, 2, "本工作；12 组全正、18/18 全胜"),
    ("逐图统计 / 95% CI / 置换检验", 0, 2, "252 条记录；12 组 p<1e-4，dz 0.95–1.74"),
    ("换训练种子 seedB", 0, 1, "已准备代码，未启动；预计 378 次训练"),
]

STATUS = {
    2: ("全", "#2e7d32", "white"),
    1: ("半", "#f9a825", "#3a2a00"),
    0: ("无", "#e0e0e0", "#666666"),
}


def draw_cell(ax, x, y, status, w=0.62, h=0.62):
    symbol, color, text_color = STATUS[status]
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                           facecolor=color, edgecolor="white", linewidth=1.2))
    ax.text(x, y, symbol, ha="center", va="center",
            fontsize=11, color=text_color, fontweight="bold")


def main():
    n = len(ROWS)
    fig, ax = plt.subplots(figsize=(14.5, 11.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, n + 1.8)
    ax.axis("off")

    fig.text(0.5, 0.975, "原论文实验覆盖 vs 本工作",
             ha="center", va="top", fontsize=20, fontweight="bold")
    fig.text(0.5, 0.945,
             "ZS-HPD 原论文（13 类核心实验） vs 三创新组合复现与扩展",
             ha="center", va="top", fontsize=11, color="#555555")

    header_y = n + 1.15
    ax.text(0.10, header_y, "实验类别", fontsize=11, fontweight="bold", va="center")
    ax.text(5.55, header_y, "原论文", fontsize=11, fontweight="bold", ha="center", va="center")
    ax.text(6.40, header_y, "本工作", fontsize=11, fontweight="bold", ha="center", va="center")
    ax.text(7.15, header_y, "说明", fontsize=11, fontweight="bold", va="center")
    ax.plot([0.05, 11.95], [header_y - 0.45, header_y - 0.45],
            color="#bdbdbd", linewidth=1)

    for i, row in enumerate(ROWS):
        y = n - i
        if row[0] == "group":
            label = row[1]
            ax.add_patch(Rectangle((0.05, y - 0.42), 11.9, 0.84,
                                   facecolor="#e8eef7", edgecolor="none"))
            ax.text(0.15, y, label, fontsize=11.5, fontweight="bold",
                    va="center", color="#1f3a5f")
            continue

        label, orig, ours, note = row
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.05, y - 0.42), 11.9, 0.84,
                                   facecolor="#fafafa", edgecolor="none"))
        ax.text(0.15, y, label, fontsize=9.4, va="center")
        draw_cell(ax, 5.55, y, orig)
        draw_cell(ax, 6.40, y, ours)
        ax.text(7.15, y, note, fontsize=8.3, va="center", color="#444444")

    # Legend
    legend_y = 0.35
    draw_cell(ax, 0.35, legend_y, 2, w=0.34, h=0.34)
    ax.text(0.58, legend_y, "全 = 完成/覆盖", fontsize=9, va="center")
    draw_cell(ax, 1.75, legend_y, 1, w=0.34, h=0.34)
    ax.text(1.98, legend_y, "半 = 部分完成", fontsize=9, va="center")
    draw_cell(ax, 3.10, legend_y, 0, w=0.34, h=0.34)
    ax.text(3.33, legend_y, "无 = 未做", fontsize=9, va="center")

    summary = (
        "结论：本工作已完成两数据集六档矩阵（252 条逐图记录、12 组汇总）和 7 类新增分析；"
        "与原论文的主要差距是 SOTA 同条件对比、真实噪声、Sd/Sr 与损失/M 消融、完整效率/可视化表。"
    )
    fig.text(0.06, 0.035, summary, fontsize=9.2, color="#333333", wrap=True)

    out = Path(__file__).resolve().parent / "paper_experiment_comparison.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
