"""Export the paired ZS-HPD ablation table as a standalone, script-free SVG."""
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET


DATASETS = (("Kodak24", 24), ("McMaster18", 18))
ARMS = {
    "full": ("完整方案", "#2355A5"),
    "x": ("移除 X", "#8C68BF"),
    "h5": ("移除 H5", "#C5792C"),
    "split": ("移除拆分", "#217F92"),
}
INK, MUTED, GRID = "#172B48", "#516682", "#DFE7F1"
LOSS, GAIN = "#B64138", "#00735E"


def _rows(matrix, metric):
    """Never compare the full group's mean to an incomplete subset's mean."""
    expected = {(ds, typ + level, arm): total for ds, total in DATASETS
                for typ in ("g", "p") for level in ("10", "25", "50")
                for arm in ("x", "h5" if typ == "g" else "split")}
    rows = {}
    for r in matrix:
        key = (r["dataset"], r["job"], r["removed"])
        n, total = int(r["n"]), int(r["total"])
        if key in rows or total != expected.get(key) or not 0 <= n <= total:
            raise ValueError(f"Unexpected ablation record {key}, n={n}/{total}")
        if not n:
            rows[key] = (0, None, None, None)
            continue
        full, score, delta = (float(r[k + "_" + metric]) for k in ("full", "value", "delta"))
        if (not all(map(math.isfinite, (full, score, delta))) or min(full, score) < 0
                or not math.isclose(score - full, delta, abs_tol=1e-7)):
            raise ValueError(f"Unpaired or invalid {metric} values for {key}")
        rows[key] = (n, full, score, delta)
    if rows.keys() != expected.keys():
        raise ValueError(f"Missing ablation records {expected.keys() - rows.keys()}")
    return rows


def _ticks(deltas, default):
    """Use one signed scale with a labeled zero and room for both signs."""
    peak = max(map(abs, deltas), default=0) or default
    base = 10 ** math.floor(math.log10(peak / 4))
    step = next(base * k for k in (1, 2, 2.5, 5, 10) if base * k >= peak / 4)
    low = min(-1, math.floor(min(deltas, default=0) / step))
    high = max(1, math.ceil(max(deltas, default=0) / step))
    return [i * step for i in range(low, high + 1)]


def draw(matrix, path, metric="psnr"):
    """Render one chart with complete scores and paired, possibly partial, changes."""
    if metric not in ("psnr", "ssim"):
        raise ValueError(metric)
    rows = _rows(matrix, metric)
    label, unit = metric.upper(), " (dB)" if metric == "psnr" else ""
    digits = 4 if metric == "psnr" else 5
    totals = dict(DATASETS)
    finished = sum(values[0] == totals[key[0]] for key, values in rows.items())
    deltas = [d for n, _, _, d in rows.values() if n]
    ticks = _ticks(deltas, 1 if metric == "psnr" else 0.01)
    peak = max((max(f, v) for n, f, v, _ in rows.values() if n), default=0)
    ceiling = max(40, 4 * math.ceil(peak / 4)) if metric == "psnr" else 1
    if peak > ceiling:
        raise ValueError("Invalid SSIM")
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", role="img",
                      width="1536", height="1410", viewBox="0 0 1536 1410",
                      style="font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif")
    ET.SubElement(root, "title").text = f"ZS-HPD 逐项消融 · {label} 分组得分与配对差值"
    ET.SubElement(root, "desc").text = (
        f"按说明组合。共 24 组对照，{finished} 组完成。差值为移除后减去相同图像上的完整方案。"
        "左图按档位列出已完成的分组结果，右图的阶段差值仅用已配对样本。")

    def rect(x, y, w, h, fill, radius=0, parent=root, **kw):
        return ET.SubElement(parent, "rect", x=f"{x:.4f}", y=str(y), width=f"{w:.4f}",
                             height=str(h), fill=fill, rx=str(radius), **kw)

    def text(x, y, value, size=16, color=INK, weight=400, align="start", parent=root):
        t = ET.SubElement(parent, "text", x=f"{x:.3f}", y=str(y), fill=color)
        t.attrib.update({"font-size": str(size), "font-weight": str(weight),
                         "text-anchor": align, "style": "font-variant-numeric:tabular-nums"})
        t.text = str(value)

    def scale(v):
        return 981 + 362 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    def show_delta(v):
        if 0 < abs(v) < 0.5 * 10 ** -digits:
            return f"{v:+.1e}"
        return f"{v:+.{digits}f}" if v else f"{0:.{digits}f}"

    rect(0, 0, 1536, 1410, "#F2F6FB")
    text(42, 38, "ZS-HPD    /    按说明组合    /    256 × 256 中心裁剪", 16, "#315A93", 600)
    text(40, 87, f"逐项消融   ·   {label} 得分与变化", 36, INK, 700)
    text(42, 121, "每次只移除一项。X 包括同图三次共识与高频补偿，泊松 λ = 10 的完整方案不做高频补偿。", 17, MUTED)
    rect(1270, 34, 224, 46, "#E0ECF9", 23)
    text(1382, 64, f"已完成 {finished} / 24 组", 19, "#204C86", 650, "middle")
    text(1492, 120, "移除后 − 完整方案", 17, MUTED, 500, "end")
    text(1084, 120, "− 下降", 17, LOSS, 600)
    text(1182, 120, "+ 提升", 17, GAIN, 600)

    for panel, (typ, title, sign, second) in enumerate((
            ("g", "裁幅高斯", "σ", "h5"), ("p", "泊松", "λ", "split"))):
        top = 147 + panel * 602
        start = top + 75
        rect(32, top, 1472, 583, "#FFFFFF", 16)
        text(54, top + 37, title, 23, INK, 700)
        text(190, top + 37, "噪声档", 15, MUTED, 600)
        text(283, top + 37, "对照方案", 15, MUTED, 600)
        text(437, top + 37, "配对数", 15, MUTED, 600, "middle")
        text(508, top + 29, f"分组均值    {label}{unit}", 17, INK, 600)
        text(981, top + 29, f"相对完整方案    Δ{label}{unit}", 17, INK, 600)
        for i, (ds, total) in enumerate(DATASETS):
            y = start + i * 252
            rect(40, y, 132, 252, "#F3F7FC" if not i else "#EAF1FA", 6)
            text(106, y + 121, ds, 17, INK, 650, "middle")
            text(106, y + 148, f"{total} 张原图", 14, MUTED, 400, "middle")
            rect(175, y + 84, 1321, 84, "#F8FAFE")
        for j in range(5):
            x = 508 + 80 * j
            text(x, top + 60, f"{j * ceiling / 4:g}", 14, MUTED, 400, "middle")
            rect(x, start, 1, 504, GRID)
        for d in ticks:
            x = scale(d)
            text(x, top + 60, f"{d:g}", 14, MUTED, 400, "middle")
            rect(x, start, 1 if d else 2, 504, GRID if d else "#98AAC0")
        rect(951, top + 18, 1, 552, GRID)
        rect(44, start, 1448, 1, GRID)
        rect(44, start + 252, 1448, 1, "#C5D4E6")
        for i, (ds, total) in enumerate(DATASETS):
            for j, level in enumerate(("10", "25", "50")):
                y = start + 252 * i + 84 * j
                job = typ + level
                text(190, y + 48, f"{sign} = {level}", 17, INK, 600)
                arms = {a: rows[ds, job, a] for a in ("x", second)}
                refs = [f for n, f, _, _ in arms.values() if n == total]
                if refs and max(refs) - min(refs) > 1e-7:
                    raise ValueError(f"Inconsistent full scores {ds}/{job}")
                values = [("full", (total, refs[0], refs[0], None) if refs
                           else (0, None, None, None)), *arms.items()]
                for k, (arm, (n, full, score, delta)) in enumerate(values):
                    mid = y + 18 + 24 * k
                    name, color = ARMS[arm]
                    g = ET.SubElement(root, "g")
                    hint = f"{ds} · {sign} = {level} · {name} · {n}/{total}"
                    if n:
                        hint += f" · {label} {score:.{digits}f}"
                    if delta is not None:
                        hint += f" · 配对完整方案 {full:.{digits}f} · Δ {show_delta(delta)}"
                    ET.SubElement(g, "title").text = hint
                    rect(282, mid - 5, 10, 10, color, 2, g)
                    text(301, mid + 5, name, 15, INK, 500, parent=g)
                    text(437, mid + 5, f"{n} / {total}", 14, MUTED, 400, "middle", g)
                    if n == total:
                        rect(508, mid - 7, score * 320 / ceiling, 14, color, 3, g)
                        text(926, mid + 5, f"{score:.{digits}f}", 16, INK, 550, "end", g)
                    else:
                        text(524, mid + 5, "尚未齐全" if n else "等待配对", 14, MUTED, parent=g)
                    if delta is None:
                        text(1475, mid + 5, "参照" if n else "—", 14, MUTED, 400, "end", g)
                        continue
                    tint = LOSS if delta < 0 else GAIN if delta > 0 else MUTED
                    origin, end = scale(0), scale(delta)
                    if delta:
                        rect(min(origin, end), mid - 7, abs(end - origin), 14, tint, 2, g,
                             opacity="1" if n == total else "0.48")
                    text(1475, mid + 5, show_delta(delta) + (" *" if n < total else ""),
                         16, tint, 600, "end", g)

    text(42, 1366, "分组均值仅展示样本齐全的方案。各档分别统计，PSNR 和 SSIM 都是越高越好。", 16, MUTED)
    text(42, 1393, "* 浅色差值仅反映当前已配对图像。未取得任何配对数据时用破折号标记。", 16, MUTED)
    target = Path(path)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
    tmp.replace(target)
