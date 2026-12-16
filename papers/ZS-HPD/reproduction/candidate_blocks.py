"""单图去噪原型。各组沿用官方主干初始化，仅在一层激活后加入残差分支。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def project(i, o):
    return nn.Conv2d(i, o, 1, bias=False)


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x + self.alpha.tanh() * self.delta(x)


class Direction(ResidualBlock):
    """用局部结构张量的方向一致性抑制随机梯度。"""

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


class Wave(ResidualBlock):
    """Haar 低频控制三个高频子带，低频增量恒为零。"""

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


class Simple(ResidualBlock):
    """同一像素的两组通道特征相乘，再投影回原宽度。"""

    def __init__(self):
        super().__init__()
        self.p, self.q = project(48, 48), project(24, 48)
        self.dw = nn.Conv2d(48, 48, 3, 1, 1, groups=48, bias=False)

    def delta(self, x):
        a, b = self.dw(self.p(x)).chunk(2, 1)
        return self.q(a * b)


class Dynamic(ResidualBlock):
    """逐像素预测八邻域权重，所有通道共享。"""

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


class Neighbors(ResidualBlock):
    """在池化后的窗口内按余弦相似度软聚合，排除自身。"""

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


BLOCKS = {
    "dynamic": (5, Dynamic),
    "neighbors": (5, Neighbors),
    "wave": (4, Wave),
    "simplegate": (4, Simple),
    "direction": (2, Direction),
}


class ModuleCNN(nn.Module):
    def __init__(self, backbone, variant):
        super().__init__()
        self.backbone = backbone
        self.position, block_type = BLOCKS[variant]
        # 在 CPU 上单独初始化新增参数，保持后续随机序列与基线一致。
        with torch.random.fork_rng(devices=[]):
            self.block = block_type()

    def forward(self, x):
        z = x
        for i in range(1, 8):
            z = self.backbone.act(getattr(self.backbone, f"conv{i}")(z))
            if i == self.position:
                z = self.block(z)
        return self.backbone.final(z) + x
