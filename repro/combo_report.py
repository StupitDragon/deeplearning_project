"""Verify the four published score tables and summarize both paired protocols."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from combo_plot import draw


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_tables(folder, data, prefix):
    matrix = read(folder / (prefix + "matrix.csv"))
    samples = read(folder / (prefix + "per_image.csv"))
    ref = {(r["dataset"], r["job"], r["image"]): r for r in data["rows"]}
    require(len(samples) == len(ref) == 252, "sample count")
    require(len(matrix) == 12, "group count")
    groups = {}
    for row in samples:
        key = row["dataset"], row["job"], row["image"]
        expected = ref.pop(key)
        groups.setdefault(key[:2], []).append(row)
        for metric in ("psnr", "ssim"):
            raw, final = float(row["baseline_"+metric]), float(row["combo_"+metric])
            require(raw == expected["baseline_"+metric], key)
            require(final == expected[("notes_" if prefix else "combo_")+metric], key)
            require(abs(final - raw - float(row["delta_"+metric])) < 1e-10, key)
    require(not ref and len(groups) == 12, "sample keys")
    by_key = {(r["dataset"], r["job"]): r for r in data[prefix + "matrix"]}
    table = {}
    for row in matrix:
        key = row["dataset"], row["job"]
        batch = groups.pop(key)
        n = 24 if key[0] == "Kodak24" else 18
        require(n == len(batch) == int(row["images"]), key)
        for field in row:
            if field.endswith(("_psnr", "_ssim")):
                avg = statistics.mean(float(x[field]) for x in batch)
                require(math.isclose(float(row[field]), avg, abs_tol=1e-10), field)
            if field not in ("dataset", "job"):
                require(abs(float(row[field])-by_key[key][field]) < 1e-10, field)
        require(sum(float(x["delta_psnr"]) > 0 for x in batch) == int(row["wins"]), key)
        table[key] = {**by_key[key], "ssim_wins":sum(float(x["delta_ssim"]) > 0 for x in batch)}
    require(not groups, "missing group")
    return table, samples


def report(folder):
    data = json.loads((folder / "summary.json").read_bytes())
    require(data.get("stage") is None and data["state"] == "completed", "not final")
    require(data["manifest_verified_files"] == 1440, "input count")
    require(len(data["audit"]) == 12 and all(x["within_tolerance"] for x in data["audit"]), "audit")
    archive, _ = check_tables(folder, data, "")
    notes, samples = check_tables(folder, data, "notes_")
    draw(folder / "notes_matrix.csv", folder / "gain.svg")
    lower = [r for r in samples if float(r["delta_ssim"]) < 0]
    top = max(notes.values(), key=lambda r:r["delta_psnr"])
    job = lambda j: ("高斯 σ=" if j.startswith("g") else "泊松 λ=") + j[1:]
    lines = [
        "# ZS-HPD 创新整合评测", "",
        "按《说明.md》推荐顺序计算，"
        f"{sum(r['delta_psnr']>0 for r in notes.values())}/12 组平均 PSNR 提升，"
        f"{sum(r['wins'] for r in notes.values())}/252 条配对记录的 PSNR 提升。"
        f"SSIM 提升 {sum(r['ssim_wins'] for r in notes.values())} 条，下降 {len(lower)} 条。"
        f"平均 PSNR 提升最大的是 {top['dataset']} 的{job(top['job'])}，"
        f"从 {top['baseline_psnr']:.3f} dB 提高到 {top['combo_psnr']:.3f} dB。",
        "", "![各组 PSNR 增益](gain.svg)", "",
        "## 两种组合顺序", "",
        "本轮复用同一噪声观测下的三次已有训练预测。从 Kodak24 和 McMaster18 的 42 张原图各取 256 × 256 的 RGB 中心裁剪，每张图评测六档噪声，共 252 条记录。没有换种子复训。", "",
        "- **按说明组合**。高斯先平均三次预测，做 1.05 倍高频补偿，再用已知 σ 做 H5 校正。泊松取三次计数拆分预测的平均，λ=10 时关闭补偿，λ=25、50 时补偿系数为 1.05。",
        "- **归档方案复算**。高斯逐次补偿和校正后取平均。泊松三档都在取平均后补偿高频。用这套顺序核对仓库的结果表。",
        "- **基线**。高斯取三次单独预测的评分均值，泊松取同一观测上种子 0 的原始空间配对结果。高斯预测来自 8 位 PNG，泊松预测来自浮点数组。", "",
        "## 逐组对比", "",
        "除最后一列外，表中组合结果均按说明计算。PSNR 单位为 dB，95% 区间由组内逐图增益重采样 20,000 次得到。", "",
        "|数据集|噪声|基线 PSNR|组合 PSNR|ΔPSNR|95% 区间|ΔSSIM|SSIM 提升数|归档 ΔPSNR|",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for k, m in notes.items():
        lines.append(f"|{k[0]}|{job(k[1])}|{m['baseline_psnr']:.3f}|{m['combo_psnr']:.3f}|"
                     f"{m['delta_psnr']:+.4f}|[{m['ci_low']:.3f}, {m['ci_high']:.3f}]|"
                     f"{m['delta_ssim']:+.5f}|{m['ssim_wins']}/{m['images']}|{archive[k]['delta_psnr']:+.4f}|")
    lines += ["", "## 各步骤的影响", ""]
    for ds in ("Kodak24", "McMaster18"):
        def delta(key, a, b):
            m = notes[ds, key]
            return m[a+"_psnr"]-m[b+"_psnr"]
        lines.append(f"- **{ds}** 高斯 σ=50 在共识和高频补偿后加上 H5，PSNR 变化为 "
                     f"{delta('g50','combo','gain'):+.4f} dB。泊松 λ=10 关闭补偿，"
                     f"相对开启变化 {delta('p10','combo','gain'):+.4f} dB。"
                     f"泊松 λ=25、50 打开补偿，相对只取共识分别变化 "
                     f"{delta('p25','combo','consensus'):+.4f}、{delta('p50','combo','consensus'):+.4f} dB。")
    lines += ["", "组内对照只反映本批预测的处理差异。三次共识需要三份预测，总增益包含额外训练预算的影响。泊松拆分单独带来的收益仍需等预算对照。", "",
              "## SSIM 下降的记录", "", "|数据集|噪声|图像|ΔPSNR (dB)|ΔSSIM|", "|---|---|---|---:|---:|"]
    for r in lower:
        lines.append(f"|{r['dataset']}|{job(r['job'])}|{r['image']}|{float(r['delta_psnr']):+.4f}|{float(r['delta_ssim']):+.6f}|")
    lines += ["", "## 复核与文件", "",
              f"评测核验了 {data['manifest_verified_files']:,} 个输入文件。归档方案 12 组均与仓库总表在容差内一致。"
              "逐图组合结果与归档的最大绝对偏差为 "
              f"PSNR {data['per_image_max_error']['combo_psnr']:.2e} dB、SSIM {data['per_image_max_error']['combo_ssim']:.2e}。", "",
              "[整合页](http://114.116.227.0:8080/combo) · [推荐方案汇总](notes_matrix.csv) · [推荐方案明细](notes_per_image.csv) · [归档汇总](matrix.csv) · [归档明细](per_image.csv)", ""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(lines[2])


if __name__ == "__main__":
    report(Path(sys.argv[1]))
