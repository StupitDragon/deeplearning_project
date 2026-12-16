# ZS-HPD 可插入的五个网络模块

2026-12-12　研究记录与实验 TODO　·　起点 256eac1

**建议优先试第 4 层后的小波子带残差分支，再独立试同一位置的 SimpleGate。** 两者分别检验细节损失是否来自频带混合、特征间交互不足。先单独训练，才能判断哪个机制有用。

## 实验 TODO

- [x] 核对[原论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Zero-Shot_Image_Denoising_via_Hybrid_Prior-Guided_Pseudo_Sample_Generation_CVPR_2026_paper.pdf)、[官方网络](../papers/ZS-HPD/upstream/model.py)、[已有结构](../papers/ZS-HPD/reproduction/arch.py)和[训练流程](../papers/ZS-HPD/reproduction/engine.py)。排除已测的空洞卷积、SE 通道注意力与轻量 U-Net。
- [x] 检索五类模块的原始论文，设计适配单图训练的简化版本。论文提供设计依据，具体层位、门控和通道数是本次方案，尚未做全球首创性判定。
- [x] 对 Kodak24 既有输出做分区误差分析。在 CPU 内存中检查五个原型的参数量、原网络等价性、尺寸与反向传播，附复核代码。
- [x] 五个模块各完成单模块训练（Kodak01–06、σ=25、seed=1234、1500 步，与基线配对），平均 ΔPSNR 均为负，无一达到 +0.10 dB，见[筛选报告](../papers/ZS-HPD/reports/module_screen.md)。
- [ ] 去除关键机制的对照、三种子复核和外部数据集验证：按首轮协议暂不进行。

## 插入方式与选择依据

原网络使用 7 层 3×3 卷积和 1 层 1×1 输出卷积，隐藏宽度 48，参数共 126,195。局部伪图、全局伪图及最终噪图共用同一网络。每次只在一个卷积激活后加一个分支，输出为 F + tanh(α)·ΔF，α 初始为零。保持原始外层跳连、去噪公式、伪样本生成和损失函数不变。模块只读取当前输入产生的特征，训练目标与干净参考图均不可作为模块输入。

| 优先级 | 插入模块 | 激活后位置 | 新增参数 | 期望改善的区域 | 该区 MSE 降 5% 时全图 ΔPSNR | 全图 +0.10 dB 所需该区 MSE 降幅 |
|---|---|---|---:|---|---:|---:|
| 1 | 小波子带残差 | conv4 | 1,444（1.14%） | 强梯度区 | +0.111 dB | 4.53% |
| 2 | SimpleGate 乘法门控 | conv4 | 3,889（3.08%） | 多方向纹理与交叉结构 | +0.054 dB | 9.26% |
| 3 | 方向一致性引导的梯度分支 | conv2 | 1,153（0.91%） | 方向明确的边缘 | +0.056 dB | 8.83% |
| 4 | 逐像素动态滤波 | conv5 | 393（0.31%） | 低梯度区 | +0.020 dB | 24.65% |
| 5 | 窗口内相似特征聚合 | conv5 | 1,153（0.91%） | 重复强结构 | +0.024 dB | 20.80% |

**表中 PSNR 为条件换算。** 假设每图目标区域 MSE 按相同比例降低，其他像素误差不变。区域由研究假设选定，模块没有被限制在该区域内生效。区域互有重叠，各行不能相加，也不能据表推断哪一个实际增益最大。

### 1　小波子带残差分支

参考[小波图像去噪网络](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w31/Liu_Densely_Self-Guided_Wavelet_Network_for_Image_Denoising_CVPRW_2020_paper.pdf)与 [WTConv](https://arxiv.org/pdf/2407.05848)。原 SWL 在计算误差时加权频率，本方案在中间特征中区分三个细节方向。

- **结构**　对 48 通道特征做一级 Haar 分解。低频 LL 经过 1×1 卷积产生三张空间门控图，分别控制 LH、HL、HH 的逐通道 3×3 卷积。将低频增量置零，逆变换后残差相加。低频通过主路保留。
- **预期**　纹理和轮廓处的重建误差下降。重点检查屋瓦、织物、文字，以及平坦背景是否出现格纹。
- **消融**　用同尺寸普通深度卷积分支、固定门控、空间门控三组对照。若普通卷积同样有效，小波分解的额外贡献没有得到支持。若图像平移一像素后退化，检查下采样相位影响。

### 2　SimpleGate 乘法门控

参考 [NAFNet 的 SimpleGate](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670017.pdf#page=8)。[已有 SE 三种子复核](../papers/ZS-HPD/reports/arch_multiseed.md)平均只提升 0.0444 dB。SE 用全图池化生成通道权重，这里让每个像素位置上的特征直接相乘。

- **结构**　48→48 的 1×1 卷积，接逐通道 3×3 卷积，分成两组 24 通道，逐元素相乘，最后 1×1 投影回 48 通道。
- **预期**　树叶、碎石和交叉纹理的局部结构保留更好。观察乘法是否同时放大噪声，尤其是训练后期。
- **消融**　保持层位与参数量，比较乘法和两支相加。记录复杂纹理区 MSE、全图 SSIM 和逐图中位数。若收益只靠单图拉高，不能判为稳定改进。

### 3　方向一致性引导的梯度分支

参考 [GradNet](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w31/Liu_GradNet_Image_Denoising_CVPRW_2020_paper.pdf)。ZS-HPD 现有 Sobel 用于构造训练对，本方案把浅层特征梯度直接送入网络后续层。

- **结构**　将 48 通道压缩到 8 通道，固定 Sobel 求水平、垂直梯度。在 5×5 邻域估计结构张量，用方向一致性加权两组梯度绝对值，拼成 16 通道，再投影到 48 通道。
- **预期**　细电线、建筑轮廓和斜边更清楚。在交叉纹理上方向一致性偏低，可能漏掉细节。
- **消融**　直接拼接梯度、方向加权梯度和无梯度分支。比较边缘区域 MSE、梯度误差和边缘两侧有无光晕。额外检查 σ=50 时方向是否被噪声干扰。

### 4　逐像素动态滤波

参考 [ICCV 2025 IDF 的逐像素核预测](https://openaccess.thecvf.com/content/ICCV2025/papers/Kim_IDF_Iterative_Dynamic_Filtering_Networks_for_Generalizable_Image_Denoising_ICCV_2025_paper.pdf)，只取动态核这一机制。单图训练中，学习一组跨通道共享的邻居权重可把新增参数限制在 393 个。

- **结构**　用 1×1 卷积从 48 通道生成 8 个权重，对八邻域做 softmax 加权。将邻域估计与中心特征之差作为残差。中心经主路保留。
- **预期**　平坦区残余噪声下降，同时保持边界。若只改善平坦区，对全图 PSNR 的贡献有限。需要测量真实运行开销，邻居读取仍占用带宽。
- **消融**　固定均值核、整图共用的学习核、逐像素动态核。比较平坦区误差与跨边平滑程度，记录 tanh(α) 符号，负值意味着分支实际在锐化。

### 5　窗口内相似特征聚合

参考 [N³Net](https://proceedings.neurips.cc/paper_files/paper/2018/file/f0e52b27a7a5d6a1a87373dffa53dbe5-Paper.pdf)。原方法在采样时寻找相似像素。本方案在前向过程中用当前特征计算相似性，不读另一张伪图或它的像素值。

- **结构**　先用 2×2 平均池化压缩空间，再在 8×8 窗口内，以 8 维嵌入的余弦相似度加权邻居，屏蔽自身。聚合值减当前位置特征，上采样并投影。原型使用一次软加权，未实现完整的可微 K 近邻。
- **预期**　窗格、砖墙、栅栏等重复图案的断裂减少。缺少重复结构时，错配可能产生重影。窗口大小固定，池化也可能丢失精细纹理。
- **消融**　均匀聚合、打乱相似度与正常匹配。分开报告重复结构、非重复结构的误差，同时记录耗时和峰值显存。若正常匹配不优于打乱组，停止扩大。

## 怎样得出表中的数字

本机基线为 `papers/ZS-HPD/experiments/zs-hpd-20261128-154227-120c/`，Kodak24、中心裁切 256²、σ=25、种子 1234、1500 步。使用归档 clean 和 denoised PNG 做离线分区。8 位 PNG 平均 PSNR 29.7727 dB，原浮点评分日志为 29.7787 dB。分区估算只用 PNG，正式训练应保存浮点预测重新评估。

用干净图亮度的 Sobel 梯度，在 5×5 邻域算平均梯度能量。每图最高和最低四分位分别为强、弱梯度区。结构张量两个特征值之差与两者之和的比值取平方，以 0.5 为阈值划分强梯度区。重复区域只作粗略诊断，用窗口内互不重叠的 5×5 亮度块是否存在归一化相关 ≥0.85 的邻居近似，准确规则见附录。

| 区域 | 平均像素占比 | 平均平方误差占比 | 平均区域 RMSE（0–255） |
|---|---:|---:|---:|
| 强梯度 | 25.00% | 50.28% | 12.08 |
| 其中，方向一致 | 16.09% | 25.75% | 10.67 |
| 其中，多方向 | 8.91% | 24.53% | 14.27 |
| 弱梯度 | 25.00% | 9.22% | 5.07 |
| 强梯度中的重复结构 | 7.85% | 10.91% | 9.98 |

每张图的多方向区域 RMSE 都高于方向一致区域。阈值从 0.3 改到 0.7 时，多方向区误差占比从 16.03% 变到 32.99%，因此区域大小仅作诊断。令 p 为每张图目标区域的平方误差占比，r 为该区域的相对误差降幅，逐图计算 ΔPSNR = −10 log₁₀(1 − pr)，最后对 24 张图取平均。用二分法求达到 0.10 dB 的 r。

## 建议的第一轮训练

沿用[已有结构实验](../papers/ZS-HPD/reports/arch_comparison.md)的 Kodak01–06、σ=25、1500 步、AdamW、原 SWL 和采样器。先跑原网络、小波分支、SimpleGate 三组。先只用种子 1234 看机制，入围后补 2345、3456。初始化原网络后隔离新增模块的随机数流，固定逐图噪声、像素库与伪样本抽样序列。所有组都在最后一步评分，不用干净图选训练步数。

沿用仓库结构实验的三种子门槛，平均提升至少 0.10 dB，任何一个种子平均退化不超过 0.05 dB。另报逐图中位数、最差图、SSIM、耗时和显存。若效果达标，再做对应模块的消融和新图像验证。原型里的 α 初始为零，第一步只打开残差系数，之后再学习分支权重。若系数始终接近零，先核对分支的梯度和输出量级。

<details>
<summary>附录 A　可独立运行的五个原型及前向、反向检查（Python + PyTorch）</summary>

从项目根目录用项目虚拟环境运行。CPU 随机输入尺寸为 128×128、256×256 和 129×131。α=0 时检查与原网络输出逐元素相等，α=0.1 时检查有限输出以及原双频损失对所有模块参数张量的非零有限梯度。此处没有优化器更新或去噪训练。

```python
import sys, torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "papers/ZS-HPD/upstream")
from model import network, dual_band_freq_loss

torch.set_num_threads(4)
torch.manual_seed(1234)


def project(i, o):
    return nn.Conv2d(i, o, 1, bias=False)


class Add(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x + self.alpha.tanh() * self.delta(x)


class Direction(Add):
    def __init__(self):
        super().__init__()
        self.p, self.q = project(48, 8), project(16, 48)
        k = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
        self.register_buffer("k", torch.stack((k, k.T)).unsqueeze(1).repeat(8, 1, 1, 1))

    def delta(self, x):
        z = F.pad(self.p(x), (1,) * 4, mode="reflect")
        a, b = F.conv2d(z, self.k, groups=8).unflatten(1, (8, 2)).unbind(2)
        u, v, w = F.avg_pool2d(
            torch.cat((a * a, b * b, a * b), 1), 5, 1, 2, count_include_pad=False
        ).chunk(3, 1)
        coh = ((u - v).square() + 4 * w.square()) / ((u + v).square() + 1e-12)
        return self.q(torch.cat((a.abs() * coh, b.abs() * coh), 1))


class Wave(Add):
    def __init__(self):
        super().__init__()
        self.detail = nn.Conv2d(144, 144, 3, padding=1, groups=144, bias=False)
        self.band = nn.Conv2d(48, 3, 1)
        k = (
            torch.tensor(
                [
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, -1.0, 1.0, -1.0],
                    [1.0, 1.0, -1.0, -1.0],
                    [1.0, -1.0, -1.0, 1.0],
                ]
            )
            / 2
        )
        self.register_buffer("haar", k.reshape(4, 1, 2, 2).repeat(48, 1, 1, 1))

    def delta(self, x):
        h, w = x.shape[2:]
        y = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
        z = F.conv2d(y, self.haar, stride=2, groups=48).unflatten(1, (48, 4))
        low = z[:, :, 0]
        d = (
            self.detail(z[:, :, 1:].flatten(1, 2)).unflatten(1, (48, 3))
            * self.band(low).sigmoid()[:, None]
        )
        delta = torch.cat((torch.zeros_like(low[:, :, None]), d), 2).flatten(1, 2)
        return F.conv_transpose2d(delta, self.haar, stride=2, groups=48)[:, :, :h, :w]


class Dynamic(Add):
    def __init__(self):
        super().__init__()
        self.weights = nn.Conv2d(48, 8, 1)

    def delta(self, x):
        h, w = x.shape[2:]
        y = F.pad(x, (1,) * 4, mode="reflect")
        weights = self.weights(x).softmax(1).split(1, dim=1)
        return (
            sum(
                s * y[:, :, i // 3 : i // 3 + h, i % 3 : i % 3 + w]
                for i, s in zip([0, 1, 2, 3, 5, 6, 7, 8], weights)
            )
            - x
        )


class Simple(Add):
    def __init__(self):
        super().__init__()
        self.p, self.q = project(48, 48), project(24, 48)
        self.dw = nn.Conv2d(48, 48, 3, 1, 1, groups=48, bias=False)

    def delta(self, x):
        a, b = self.dw(self.p(x)).chunk(2, 1)
        return self.q(a * b)


class Neighbors(Add):
    def __init__(self):
        super().__init__()
        self.emb, self.value, self.out = project(48, 8), project(48, 8), project(8, 48)

    def delta(self, x):
        n, _, h, w = x.shape
        z = F.avg_pool2d(F.pad(x, (0, -w % 16, 0, -h % 16), mode="reflect"), 2)
        r, c = z.shape[2] // 8, z.shape[3] // 8

        def windows(y):
            return y.reshape(n, 8, r, 8, c, 8).permute(0, 2, 4, 3, 5, 1).reshape(-1, 64, 8)

        q, v = F.normalize(windows(self.emb(z)), dim=-1), windows(self.value(z))
        logits = (q @ q.transpose(1, 2)) * 10
        a = logits.masked_fill(
            torch.eye(64, dtype=torch.bool, device=x.device), -torch.inf
        ).softmax(-1)
        d = (
            (a @ v - v)
            .reshape(n, r, c, 8, 8, 8)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(n, 8, 8 * r, 8 * c)
        )
        return self.out(
            F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)[
                :, :, :h, :w
            ]
        )


base = network(3)
count = lambda m: sum(p.numel() for p in m.parameters())
print("base", count(base))


def forward(x, module=None, at=None):
    z = x
    for i in range(1, 8):
        z = base.act(getattr(base, "conv" + str(i))(z))
        if i == at:
            z = module(z)
    return base.final(z) + x


inputs = [torch.rand(1, 3, h, w) for h, w in [(128, 128), (256, 256), (129, 131)]]
with torch.no_grad():
    refs = [base(x) for x in inputs]
for cls, at in [(Direction, 2), (Wave, 4), (Dynamic, 5), (Simple, 4), (Neighbors, 5)]:
    module = cls()
    with torch.no_grad():
        for x, ref in zip(inputs, refs):
            assert torch.equal(forward(x, module, at), ref)
        module.alpha.fill_(0.1)
    for x in inputs:
        module.zero_grad(set_to_none=True)
        base.zero_grad(set_to_none=True)
        out = x - forward(x, module, at)
        assert out.shape == x.shape and torch.isfinite(out).all()
        loss = dual_band_freq_loss(out, torch.rand_like(out))
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    print(
        cls.__name__,
        at,
        count(module),
        round(count(module) * 100 / count(base), 2),
        "PASS",
        flush=True,
    )
```

</details>

<details>
<summary>附录 B　复算分区统计和条件增益（Python + NumPy + SciPy + Pillow）</summary>

从项目根目录运行，需要上述实验归档中的 clean、denoised 和 images.jsonl。打印顺序为弱梯度、强梯度、方向一致、多方向、重复强结构。分区统计的第四列为输出梯度在参考梯度上的投影系数。

```python
from pathlib import Path
import numpy as np, json
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

root = Path("papers/ZS-HPD/experiments/zs-hpd-20261128-154227-120c")
rows = [json.loads(l) for l in (root / "images.jsonl").read_text().splitlines()]
assert len(rows) == len({r["name"] for r in rows}) == 24


def grad(x):
    y = x @ np.array([0.299, 0.587, 0.114])
    return np.stack([sobel(y, axis=k) / 8 for k in (0, 1)], axis=-1)


t = []
checks = []
sensitivity = []
for row in rows:
    g, d = [
        np.array(
            Image.open(root / "outputs" / k / row["name"]).convert("RGB"), dtype=np.float64
        )
        / 255
        for k in ("clean", "denoised")
    ]
    assert g.shape == d.shape == (256, 256, 3)
    e = ((g - d) ** 2).mean(-1)
    checks.append([-10 * np.log10(e.mean()), row["psnr_final"]])
    a = grad(g)
    b = grad(d)
    u, v = uniform_filter(a * a, (5, 5, 1)).transpose(2, 0, 1)
    w = uniform_filter(a.prod(-1), 5)
    intensity = u + v
    coh = ((u - v) ** 2 + 4 * w * w) / (intensity**2 + 1e-12)
    low, hi = np.quantile(intensity, [0.25, 0.75])
    m = intensity >= hi
    masks = [intensity <= low, m, m & (coh >= 0.5), m & (coh < 0.5)]
    sensitivity.append([e[m & (coh < cut)].sum() / e.sum() for cut in [0.3, 0.5, 0.7]])
    # 按近邻原型的 16×16 窗口测量，忽略自身附近的重叠块
    gy = g @ np.array([0.299, 0.587, 0.114])
    pos = np.indices((8, 8)).reshape(2, 64).T * 2
    valid = np.max(abs(pos[:, None] - pos[None, :]), axis=-1) >= 6
    patches = np.lib.stride_tricks.sliding_window_view(
        np.pad(gy, 2, mode="reflect"), (5, 5)
    )[::2, ::2]
    p = patches.reshape(16, 8, 16, 8, 25).transpose(0, 2, 1, 3, 4).reshape(-1, 64, 25)
    p = p - p.mean(-1, keepdims=True)
    p = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-12)
    match = (((p @ p.transpose(0, 2, 1)) >= 0.85) & valid).any(-1)
    repeat = (
        match.reshape(16, 16, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(128, 128)
        .repeat(2, 0)
        .repeat(2, 1)
    )
    masks.append(repeat & m)
    scores = []
    for mask in masks:
        scores.append(
            [
                mask.mean(),
                e[mask].sum() / e.sum(),
                np.sqrt(e[mask].mean()) * 255,
                (a[mask] * b[mask]).sum() / ((a[mask] ** 2).sum() + 1e-12),
            ]
        )
    t.append(scores)
t = np.array(t)
for i in range(5):
    lo, hi = 0, 1
    for j in range(40):
        rate = (lo + hi) / 2
        if np.mean(-10 * np.log10(1 - rate * t[:, i, 1])) < 0.1:
            lo = rate
        else:
            hi = rate
    print("min relative reduction for 0.10 dB", i, 100 * hi)
print(t.mean(0))
print(-10 * np.log10(1 - 0.05 * t[:, :, 1]).mean(0))
print(
    "PNG and log", np.mean(checks, axis=0), np.max(np.abs(np.subtract(*np.array(checks).T)))
)
print("sensitivity", np.mean(sensitivity, axis=0))
print("order", sum(t[:, 3, 2] > t[:, 2, 2]))
```

</details>
