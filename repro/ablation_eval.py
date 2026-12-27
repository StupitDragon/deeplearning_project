"""Paired leave-one-out evaluation of the recommended ZS-HPD combination."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

from combo_evaluate import gain, h5, load_array, load_png, psnr, publish, write_csv

INPUT_SHA = "3a10893d813593326896ff586be13589a54307b0ad1f9663c6c524bc591c7de5"
JOBS = ("g10", "g25", "g50", "p10", "p25", "p50")
METRICS = ("psnr", "ssim")
SETS = (("Kodak24", "kodak", "kodim", 24), ("McMaster18", "mcmaster", "McM", 18))
PROTOCOL = "notes-v1-x-includes-consensus-and-gain"


def check(test, label):
    if not test:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(gt, x):
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(0)
    with torch.no_grad():
        values = [psnr(gt, x), float(upstream_ssim(tensor(gt), tensor(x)))]
    check(np.isfinite(values).all(), "Non-finite scores")
    return values


def full_result(preds, job):
    mean = np.mean(preds, axis=0)
    if job[0] == "g":
        return h5(gain(mean), int(job[1:]))
    return mean if job == "p10" else gain(mean)


def without_x(gt, preds, job):
    # X includes both K=3 averaging and high-frequency compensation.
    # Score three *single* estimates before averaging metrics, never pixels.
    outputs = [h5(p, int(job[1:])) for p in preds] if job.startswith("g") else preds
    return np.mean([score(gt, p) for p in outputs], axis=0).tolist()


def base_row(z, folder, dataset, job, image, ref):
    g = job[0] == "g"
    gt = load_png(z, folder+"clean.png")
    if g:
        gt = gt.astype(np.float64)
        preds = [load_png(z, folder+f"r{i}.png").astype(np.float64) for i in range(3)]
        baseline = np.mean([score(gt, p) for p in preds], axis=0).tolist()
    else:
        preds = [load_array(z, folder+f"r{i}.npy") for i in range(3)]
        baseline = score(gt, load_array(z, folder+"orig.npy"))
    full = score(gt, full_result(preds, job))
    for i, metric in enumerate(METRICS):
        tol = 2e-5 if i == 0 else 2e-6
        check(abs(full[i]-float(ref["combo_"+metric])) < tol, "full mismatch: "+folder)
        check(abs(baseline[i]-float(ref["baseline_"+metric])) < tol, "baseline mismatch: "+folder)
    row = dict(dataset=dataset, job=job, image=image, folder=folder,
               full=full, baseline=baseline, x=without_x(gt, preds, job))
    if g:
        row["h5"] = score(gt, gain(np.mean(preds, axis=0)))
        for i, metric in enumerate(METRICS):
            check(abs(row["h5"][i]-float(ref["gain_"+metric])) < 2e-6, "gain mismatch: "+folder)
    else:
        row["split0"] = score(gt, preds[0])
    return row


def extra_scores(z, row, training, manifest):
    folder = row["folder"]
    items = [training / folder / f"orig{s}.json" for s in (1, 2)]
    if not all(f.is_file() for f in items):
        return None
    preds = [load_array(z, folder+"orig.npy")]
    for seed, meta in enumerate(items, 1):
        m = json.loads(meta.read_bytes())
        check(m["input_sha256"] == manifest[folder+"noisy.npy"]["sha256"] and
              m["input_key"] == folder+"noisy.npy" and m["job"] == row["job"] and
              m["dataset"] == row["dataset"] and m["image"] == row["image"] and
              m["steps"] == 1500 and m["seed"] == seed and m["device"] == "cpu",
              f"Training protocol mismatch: {meta}")
        raw = meta.with_suffix(".npy").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == m["sha256"], "Bad prediction hash "+str(meta))
        x = np.load(io.BytesIO(raw), allow_pickle=False)
        check(x.shape == (3, 256, 256) and x.dtype == np.float32 and
              np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "Invalid array "+str(meta))
        preds.append(x)
    gt = load_png(z, folder+"clean.png")
    return score(gt, full_result(preds, row["job"]))


def as_pair(row, removed):
    # The single-seed secondary diagnostic compares split seed 0 with orig seed 0.
    diagnostic = removed == "single"
    parent = row["split0"] if diagnostic else row["full"]
    scores = row["baseline"] if diagnostic else row.get(removed)
    item = {k:row[k] for k in ("dataset", "job", "image")}
    item.update(removed=removed, status="pending" if scores is None else "paired")
    for i, metric in enumerate(METRICS):
        item["baseline_"+metric] = row["baseline"][i]
        item["full_"+metric] = parent[i]
        item["value_"+metric] = scores[i] if scores is not None else None
        item["delta_"+metric] = scores[i]-parent[i] if scores is not None else None
        item["vs_base_"+metric] = scores[i]-row["baseline"][i] if scores is not None else None
    return item


def group(items):
    first = items[0]
    matched = [x for x in items if x["status"] == "paired"]
    n = len(matched)
    summary = {k:first[k] for k in ("dataset", "job", "removed")}
    summary.update(n=n, total=len(items), status="complete" if n==len(items) else "partial" if n else "pending")
    for metric in METRICS:
        for col in ("baseline", "full", "value", "delta", "vs_base"):
            key = col+"_"+metric
            summary[key] = float(np.mean([r[key] for r in matched])) if n else None
        delta = np.array([r["delta_"+metric] for r in matched])
        summary["wins_"+metric] = int((delta>0).sum()) if n else None
        bounds = [None, None]
        if n == len(items) and n > 1:
            sample = np.random.default_rng(20261219).choice(delta, (20000,n))
            bounds = np.percentile(sample.mean(axis=1), [2.5,97.5]).tolist()
        summary["lo_"+metric], summary["hi_"+metric] = bounds
    return summary


def render(out, records):
    from ablation_plot import draw
    matrix, rows, diagnostic = [], [], []
    for dataset, _, _, count in SETS:
        for job in JOBS:
            batch = [r for r in records if r["dataset"] == dataset and r["job"] == job]
            check(len(batch) == count and len({r["image"] for r in batch}) == count,"missing records")
            for removed in ("x","h5" if job.startswith("g") else "split"):
                part = [as_pair(r, removed) for r in batch]
                matrix.append(group(part))
                rows.extend(part)
            if job.startswith("p"):
                diagnostic += [as_pair(r,"single") for r in batch]
    single = [group([r for r in diagnostic if r["dataset"]==ds and r["job"]==j])
              for ds,_,_,_ in SETS for j in JOBS[3:]]
    check((len(matrix),len(rows),len(diagnostic))==(24,504,126), "wrong table size")
    done = sum(m["n"] for m in matrix)
    summary = dict(state="completed" if done==504 else "training", protocol=PROTOCOL,
                   updated=time.time(), matrix=matrix, paired=done, expected=504,
                   completed_groups=sum(m["status"]=="complete" for m in matrix),
                   checked_full=len(records), input_sha256=INPUT_SHA, single=single)
    outputs = ["matrix.csv", "per_image.csv", "single_seed.csv", "psnr.svg", "ssim.svg"]
    for name, batch in zip(outputs[:3], (matrix,rows,diagnostic)):
        write_csv(out/(name+".next"),batch)
    for metric in METRICS:
        draw(matrix, out/(metric+".svg.next"), metric=metric)
    for name in outputs:
        os.replace(out/(name+".next"),out/name)
    with zipfile.ZipFile(out/"results.next","w",zipfile.ZIP_DEFLATED) as package:
        for name in outputs:
            package.write(out/name,name)
        package.writestr("summary.json",json.dumps(summary,allow_nan=False))
    with zipfile.ZipFile(out/"results.next") as package:
        check(package.testzip() is None, "Damaged bundle")
    os.replace(out/"results.next",out/"results.zip")
    publish(out/"summary.json", summary)
    (out/"failure.json").unlink(missing_ok=True)
    print("Published", done, "/504", summary["completed_groups"], "/24 groups", flush=True)
    return done


def run(args):
    global upstream_ssim
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.paper/"papers/ZS-HPD/upstream"))
    from utils import ssim_torch as upstream_ssim
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    check(digest(args.inputs)==INPUT_SHA, "Input ZIP mismatch")
    with args.reference.open(encoding="utf-8-sig",newline="") as f:
        ref = {(r["dataset"],r["job"],r["image"]):r for r in csv.DictReader(f)}
    check(len(ref)==252,"Bad reference")
    records = []
    with zipfile.ZipFile(args.inputs) as z:
        manifest = json.loads(z.read("manifest.json"))["files"]
        check(len(manifest)==1440, "Bad manifest")
        for ds, short, stem, count in SETS:
            for job in JOBS:
                for i in range(1,count+1):
                    name = stem + f"{i:02d}"
                    path = f"{short}/{job}/{name}/"
                    records.append(base_row(z,path,ds,job,name,ref[ds,job,name]))
                print(ds, job, len(records), flush=True)
        last = -1
        while True:
            for row in records:
                if row["job"].startswith("p") and "split" not in row:
                    values = extra_scores(z,row,args.training,manifest)
                    if values is not None:
                        row["split"] = values
            ready = sum("split" in r for r in records)
            if ready != last:
                render(out,records)
                last = ready
            if ready == 126:
                with (out/"per_image.csv").open(encoding="utf-8-sig", newline="") as f:
                    final = list(csv.DictReader(f))
                check(len({(r["dataset"],r["job"],r["image"],r["removed"]) for r in final})==504,
                      "Not all distinct ablations scored")
                check(all(r["status"]=="paired" and all(abs(float(r["value_"+k])-float(r["full_"+k])-
                          float(r["delta_"+k]))<1e-10 for k in METRICS) for r in final),
                      "Inconsistent paired differences")
                publish(out/"verified.done",dict(finished=time.time(),pairs=504,
                                                 archive_sha256=digest(out/"results.zip")))
                break
            if not args.watch:
                break
            time.sleep(25)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","paper","reference","out","training"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--watch",action="store_true")
    args = p.parse_args()
    try:
        run(args)
    except Exception:
        args.out.mkdir(exist_ok=True,parents=True)
        publish(args.out/"failure.json",dict(time=time.time()))
        raise
