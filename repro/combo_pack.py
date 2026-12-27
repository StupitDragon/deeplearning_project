"""Make a standalone ZIP for CPU scoring of the twelve archived Paper groups.

Reads the working copy, including ignored prediction folders. No PyTorch or
unpickling is required. Float arrays in the ZIP are HWC float32 with RGB order.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1234, 2345, 3456)
# All archived caches share this exact data.pkl layout: one FloatStorage on
# CPU, offset 0, [1,3,256,256], strides [196608,65536,256,1]. Never unpickle it.
TENSOR_HEADER = 'a66e2fbe8116cdd104ea0dce4945f22be3b90e1ef9e51aa6bf4d9817fc464688'


def check(cond, path):
    if not cond:
        raise ValueError(f'Input or protocol mismatch: {path}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rgb(data, crop=False):
    with Image.open(io.BytesIO(data)) as im:
        if crop:
            x, y = (round((a - 256) / 2) for a in im.size)
            check(min(x, y) >= 0, im.size)
            im = im.convert('RGB').crop((x, y, x + 256, y + 256))
        check(im.mode == 'RGB' and im.size == (256, 256), (im.mode, im.size))
        return np.array(im)


def png(arr):
    stream = io.BytesIO()
    Image.fromarray(arr).save(stream, format='PNG', compress_level=3)
    return stream.getvalue()


def tensor(data, stem):
    with ZipFile(io.BytesIO(data)) as z:
        check(sha(z.read(stem + '/data.pkl')) == TENSOR_HEADER, stem)
        check(z.read(stem + '/byteorder') == b'little', stem)
        x = np.frombuffer(z.read(stem + '/data/0'), dtype='<f4').reshape(3, 256, 256)
        check(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1, stem)
        return x.transpose(1, 2, 0)


def npy(arr):
    stream = io.BytesIO()
    np.save(stream, np.ascontiguousarray(arr), allow_pickle=False)
    return stream.getvalue()


def pack(paper, destination):
    base = paper / 'papers' / 'ZS-HPD'
    reports = base / 'reports'
    combo = paper / 'deliverables' / 'combo-innovations-2026-12-13'
    mc = combo / 'mcmaster' / 'run' / 'full'
    manifest = dict(format_version=1, crop=256, channels='RGB', array_format='HWC float32',
                    gaussian_seeds=list(SEEDS), poisson_split_seeds=[0, 1, 2],
                    poisson_baseline_seed=0, steps=1500, sources={}, files={}, groups={},
                    note='All PNGs RGB8. Kodak Gaussian noise stored as PNG only. '
                         'Poisson observations are unbounded above. Each group uses a shared observation.')

    def read(path):
        data = path.read_bytes()
        key = path.relative_to(paper).as_posix()
        digest = sha(data)
        check(manifest['sources'].setdefault(key, digest) == digest, path)
        return data

    def array(path):
        a = np.load(io.BytesIO(read(path)), allow_pickle=False)
        check(a.shape == (1, 3, 256, 256) and a.dtype == np.float32 and np.isfinite(a).all(), path)
        return a[0].transpose(1, 2, 0)

    with ZipFile(destination, mode='w', compression=ZIP_DEFLATED, compresslevel=3) as z:
        def put(name, data, source):
            check(name not in manifest['files'], name)
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=3)
            manifest['files'][name] = {'sha256': sha(data), 'source': source.relative_to(paper).as_posix()}

        for dataset, folder, stem, count, gdirs in [
            ('kodak', 'kodak24', 'kodim', 24, [reports / '_consensus_s10', reports / '_consensus_full',
                                              reports / '_consensus_s50']),
            ('mcmaster', 'mcmaster18', 'McM', 18, [mc / 'g10', reports / '_mcmaster_full', mc / 'g50']),
        ]:
            kodak = dataset == 'kodak'
            names = [f'{stem}{i:02}' for i in range(1, count + 1)]
            originals = {n: base / 'datasets' / folder / (n + '.png') for n in names}
            gt = {n: rgb(read(path), crop=True) for n, path in originals.items()}
            gt_png = {n: png(x) for n, x in gt.items()}
            for typ in ('g', 'p'):
                for level, gdir in zip((10, 25, 50), gdirs):
                    job = f'{typ}{level}'
                    group = f'{dataset}/{job}'
                    print(group, count, flush=True)
                    if not kodak and job != 'g25':
                        protocol = json.loads(read(mc / job / 'protocol.json'))
                        check(protocol['job'] == job and protocol['images'] == count and
                              protocol['steps'] == 1500 and protocol['crop'] == 256 and
                              protocol['seeds'] == (list(SEEDS) if typ == 'g' else [0, 1, 2]), group)
                        for n, path in originals.items():
                            check(protocol['sha256'][n] == manifest['sources'][path.relative_to(paper).as_posix()], path)
                    if typ == 'g':
                        for seed in SEEDS:
                            run = gdir / f'r{seed}'
                            check(json.loads(read(run / 'state.json'))['status'] == 'completed', run)
                            rows = [json.loads(x) for x in read(run / 'images.jsonl').splitlines()]
                            observed = sorted((x['name'], x['seed'], x['steps']) for x in rows)
                            check(observed == [(n + '.png', seed * 1000 + i, 1500)
                                               for i, n in enumerate(names)], run)
                    for n in names:
                        prefix = f'{group}/{n}/'
                        put(prefix + 'clean.png', gt_png[n], originals[n])
                        if typ == 'g':
                            cache = gdir / 'noise_cache' / (n + '.pt')
                            noisy = tensor(read(cache), n)
                            display = (noisy * 255 + .5).clip(0, 255).astype(np.uint8)
                            if not kodak:
                                put(prefix + 'noisy.npy', npy(noisy), cache)
                            for k, seed in enumerate(SEEDS):
                                out = gdir / f'r{seed}' / 'outputs'
                                clean = out / 'clean' / (n + '.png')
                                obs = out / 'noisy' / (n + '.png')
                                pred = out / 'denoised' / (n + '.png')
                                check(np.array_equal(rgb(read(clean)), gt[n]), clean)
                                observed = read(obs)
                                check(np.array_equal(rgb(observed), display), obs)
                                if k == 0:
                                    put(prefix + 'noisy.png', observed, obs)
                                data = read(pred)
                                rgb(data)
                                put(prefix + f'r{k}.png', data, pred)
                        else:
                            run = combo / 'run' / f'lam{level}_sameinput' if kodak else mc / job
                            meta = run / 'meta' if kodak else run
                            ref = paper / 'members' / 'pkg_poisson' / f'preds_lam{level}'
                            ypath = meta / f'{n}_noisy.npy'
                            y = array(ypath)
                            check(y.min() >= 0 and np.abs(y * level - np.rint(y * level)).max() < 2e-5, ypath)
                            put(prefix + 'noisy.npy', npy(y), ypath)
                            gold = gt[n].astype(np.float32) / 255
                            if kodak:
                                check(np.array_equal(gold, array(meta / f'{n}_gt.npy')), prefix)
                            for suffix, tag in [('s0_orig', 'orig'), ('s0_pois_split', 'r0'),
                                                ('s1_pois_split', 'r1'), ('s2_pois_split', 'r2')]:
                                parent = run
                                if kodak and ((level == 10 and tag in ('orig', 'r0')) or
                                              (level == 50 and tag == 'orig')):
                                    parent = ref
                                    check(np.array_equal(y, array(ref / f'{n}_{suffix}_noisy.npy')), prefix)
                                    check(np.array_equal(gold, array(ref / f'{n}_{suffix}_gt.npy')), prefix)
                                path = parent / f'{n}_{suffix}_pred.npy'
                                pred = array(path)
                                check(0 <= pred.min() <= pred.max() <= 1, path)
                                put(prefix + tag + '.npy', npy(pred), path)
                    manifest['groups'][group] = names
        check(len(manifest['groups']) == 12 and len(manifest['files']) == 1440, 'group/file count')
        z.writestr(ZipInfo('manifest.json'), json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                   compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(destination) as z:
        check(len(z.namelist()) == len(manifest['files']) + 1, 'unexpected zip entry')
        check(json.loads(z.read('manifest.json')) == manifest, 'manifest')
        for name, spec in manifest['files'].items():
            check(sha(z.read(name)) == spec['sha256'], name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'Paper')
    parser.add_argument('--out', type=Path, default=ROOT / 'tmp' / 'combo-inputs.zip')
    args = parser.parse_args()
    check(not args.out.resolve().is_relative_to(args.source.resolve()), 'output inside Paper')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        target = Path(tmp) / args.out.name
        pack(args.source, target)
        with target.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        os.replace(target, args.out)
        print('Verified', args.out, args.out.stat().st_size, digest)
