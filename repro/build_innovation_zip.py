"""Assemble the completed Kodak24 experiments from the three private exports."""
import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGES = [f'kodim{i:02d}' for i in range(1, 25)]
ARMS = ('fixed', 'unfiltered', 'confidence')
BASE = 'runs/kodak24-sigma25-official/'
CODE = ('train.py dataset_check.py innovation_train.py bank_update.py bank_eval.py '
        'monitor.py innovation_api.py innovation_download.py build_innovation_zip.py '
        'dashboard.html comparison.js innovation.html innovation.js').split()
README = """ZS-HPD · Kodak24 置信度像素库实验 V1

先打开 paired.csv 查看 σ=25、50 的 144 条逐图结果。每张图的三行依次是固定库、
无筛选更新、置信度更新。delta 列为相对同图固定库的差值。单种子结果仅供探索。
匹配率为干净亮度图块 RMSE 不超过 10/255 的唯一非自身候选占比。
错误保留率为四次更新时旧错误候选仍留在库中的比例均值。时间单位为秒。

runs/ 下有原方法复现和两组创新实验。各组 summary.json 为原始汇总。
创新实验 images/ 下按图保存输入、去噪图、曲线、更新记录和最终模型。
模型仅含 PyTorch state_dict，不含优化器、预热检查点或续训状态。
datasets/Kodak24/ 为输入原图。upstream/ 为作者发布代码。
SHA256SUMS 可用于核对文件。原始评分来自浮点预测，PNG 仅供查看。

如需重训，在单独的副本中移出 runs/，按 environment.lock.txt 准备 Python 3.11 环境。
运行 python train.py --sigma 25 复现原方法，再分别运行
python innovation_train.py --sigma 50 和 python innovation_train.py --sigma 25。
实验使用中心 256×256 裁剪，每图训练 1500 步，三个分支共享前 500 步。
"""


def build(exports, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with (zipfile.ZipFile(exports/'inputs.zip') as inputs,
              zipfile.ZipFile(exports/'results.zip') as results,
              zipfile.ZipFile(exports/'weights.zip') as weights,
              zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as out):
            hashes = {}

            def add(name, data):
                hashes[name] = hashlib.sha256(data).hexdigest()
                out.writestr(name, data)

            for name in CODE:
                add(name, (ROOT/name).read_bytes())
            for name in ('test_bank_update.py', 'test_dataset.py', 'test_monitor.py',
                         'test_innovation_api.py', 'test_innovation_download.py'):
                if (ROOT/name).is_file():
                    add(name, (ROOT/name).read_bytes())
            for name in ('dataset-manifest.json', 'environment.lock.txt', 'crop-equivalence.json',
                         'first-image-verification.json', BASE+'config.json', BASE+'status.json',
                         BASE+'summary.json', BASE+'metrics.jsonl', BASE+'clean.png',
                         BASE+'noisy.png', BASE+'denoised.png'):
                add(name, results.read(name))
            for name in 'denoise_real.py denoise_syn.py model.py tools.py utils.py config.toml config_real.toml README.md'.split():
                add('upstream/'+name, results.read('upstream/'+name))
            if len(json.loads(results.read(BASE+'summary.json'))) != 24:
                raise ValueError('Incomplete official run')
            for image in IMAGES:
                name = f'datasets/Kodak24/{image}.png'
                add(name, inputs.read(name))
                add(BASE+image+'.pt', weights.read(BASE+image+'.pt'))
                for suffix in ('.png', '-metrics.jsonl'):
                    name = BASE+image+suffix
                    if name in results.namelist():
                        add(name, results.read(name))

            buf = io.StringIO(newline='')
            table = csv.writer(buf)
            keys = 'psnr ssim match_precision match_rmse texture_precision flat_precision effective_seconds'.split()
            table.writerow(['sigma', 'image', 'arm', *keys, 'bad_match_persistence', 'delta_psnr', 'delta_ssim'])
            for sigma in (25, 50):
                run = f'runs/innovation-v1-sigma{sigma}/'
                for filename in ('manifest.json', 'status.json', 'summary.json'):
                    add(run+filename, results.read(run+filename))
                manifest = json.loads(results.read(run+'manifest.json'))
                for prefix, key in [('', 'code_hashes'), ('upstream/', 'upstream_hashes'),
                                    ('datasets/Kodak24/', 'input_hashes')]:
                    for name, digest in manifest[key].items():
                        if hashes.get(prefix+name) != digest:
                            raise ValueError('Digest mismatch for '+prefix+name)
                rows = json.loads(results.read(run+'summary.json'))
                records = {(r['image'], r['arm']): r for r in rows}
                if len(rows) != 72 or any(r['step'] != 1500 for r in rows):
                    raise ValueError('Incomplete '+run)
                for image in IMAGES:
                    folder = run+'images/'+image+'/'
                    for suffix in ('clean.png', 'noisy.png', 'confidence-acceptance.png', 'unfiltered-acceptance.png'):
                        add(folder+suffix, results.read(folder+suffix))
                    fixed = records[image+'.png', 'fixed']
                    for arm in ARMS:
                        row = records[image+'.png', arm]
                        if len(row['update_events']) != 4 or row['fork_hash'] != fixed['fork_hash']:
                            raise ValueError('Invalid pairing for '+folder+arm)
                        retained = statistics.mean(e['bad_match_persistence'] for e in row['update_events'])
                        table.writerow([sigma, row['image'], arm, *(row[k] for k in keys), retained,
                                        row['psnr']-fixed['psnr'], row['ssim']-fixed['ssim']])
                        for suffix in ('-denoised.png', '-events.json', '-metrics.jsonl'):
                            name = folder+arm+suffix
                            add(name, results.read(name))
                        name = folder+arm+'-model.pt'
                        add(name, weights.read(name))
            add('paired.csv', buf.getvalue().encode('utf-8-sig'))
            add('README.txt', README.encode('utf-8-sig'))
            out.writestr('SHA256SUMS', ''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
            if bad:
                raise ValueError('Corrupt member '+bad)
        with tmp.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        os.replace(tmp, output)
        print(output.stat().st_size, digest)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exports', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    build(options.exports, options.output)
