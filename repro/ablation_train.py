"""Train missing orig predictions on exactly the archived Poisson observations.

The matching orig seed 0 is in combo-inputs.zip. This worker only sees noisy
arrays, never ground truth or split outputs. Run one worker per output directory.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import numpy as np


STEPS = 1500
TOTAL = 252
SETS = (("kodak", "Kodak24", "kodim", 24), ("mcmaster", "McMaster18", "McM", 18))
JOBS = ("p10", "p25", "p50")
SEEDS = (1, 2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def publish(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def publish_json(path, data):
    publish(path, json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8"))


def tasks(manifest):
    require(manifest["crop"] == 256 and manifest["steps"] == STEPS and
            manifest["poisson_baseline_seed"] == 0 and
            manifest["poisson_split_seeds"] == [0, 1, 2], "Incompatible protocol")
    for i in range(1, 25):
        for dataset, label, stem, count in SETS:
            if i > count:
                continue
            image = f"{stem}{i:02d}"
            for job in JOBS:
                group = f"{dataset}/{job}"
                require(manifest["groups"][group][i-1] == image, "Image order mismatch")
                key = f"{group}/{image}/noisy.npy"
                for sd in SEEDS:
                    yield dict(dataset=label, job=job, image=image, seed=sd,
                               steps=STEPS, input_key=key, index=i,
                               input_sha256=manifest["files"][key]["sha256"],
                               bank_seed=6000 + 5000*sd + i,
                               model_seed=7000*sd + i, training_seed=7000*sd + i + 99991)


def noisy(archive, task):
    raw = archive.read(task["input_key"])
    require(digest(raw) == task["input_sha256"], "Input hash mismatch")
    hwc = np.load(io.BytesIO(raw), allow_pickle=False)
    require(hwc.shape == (256, 256, 3) and hwc.dtype == np.float32 and
            np.isfinite(hwc).all() and hwc.min() >= 0, "Invalid Poisson array")
    counts = hwc * int(task["job"][1:])
    require(np.max(abs(counts - np.rint(counts))) < 2e-5, "Expected integer counts")
    # Preserve observations above 1.0, as in run_matrix.train_poisson.
    return np.ascontiguousarray(hwc.transpose(2, 0, 1)[None])


def prediction_path(root, task):
    return (root / task["input_key"]).with_name(f"orig{task['seed']}.npy")


def check_prediction(pred):
    require(pred.shape == (3, 256, 256) and pred.dtype == np.float32 and
            np.isfinite(pred).all() and 0 <= pred.min() <= pred.max() <= 1,
            "Invalid prediction")


def completed(path, task):
    # A .json sidecar is the commit marker for this individual prediction.
    meta = path.with_suffix(".json")
    if not meta.exists():
        return None
    row = json.loads(meta.read_bytes())
    require(all(row.get(k) == v for k, v in task.items()), f"Different protocol: {meta}")
    raw = path.read_bytes()
    require(digest(raw) == row["sha256"], f"Corrupt prediction: {path}")
    check_prediction(np.load(io.BytesIO(raw), allow_pickle=False))
    require(math.isfinite(row["seconds"]) and row["seconds"] > 0, f"Invalid duration: {meta}")
    return row["seconds"]


def train(torch, model, tools, task, y, checkpoint, resume, tick):
    def seed(s):
        torch.manual_seed(s)
        np.random.seed(s & 0xFFFFFFFF)

    start = time.monotonic()
    offset = resume["elapsed"] if resume else 0.0
    elapsed = lambda: offset + (time.monotonic() - start)
    first = resume["step"] if resume else 0
    tick("training" if resume else "building_bank", first, offset)
    ds = tools.content_aware_downsample_larger_region(y)
    if resume:
        bank, bank_seconds = resume["bank"], resume["bank_seconds"]
        require(bank.shape == (1, 256, 256, 8, 2) and bank.dtype == torch.long and
                0 <= bank.min() and bank.max() <= 255, "Invalid checkpoint bank")
    else:
        seed(task["bank_seed"])
        with torch.no_grad():
            bank = tools.build_random_blank(
                y, patch_size=9, M=8, num_random_candidates_per_anchor=1024,
                similarity_metric="l1", anchor_processing_batch_size=512,
                sigma=15, device=y.device)
        bank_seconds = elapsed()
    seed(task["model_seed"])
    net = model.network(3).to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [500, 1000], gamma=.5)
    seed(task["training_seed"])
    if resume:
        net.load_state_dict(resume["network"])
        opt.load_state_dict(resume["optimizer"])
        sch.load_state_dict(resume["scheduler"])
        torch.set_rng_state(resume["rng"])
    tick("training", first, elapsed())
    for st in range(first, STEPS):
        net.train()
        d1, d2 = ds[:2] if st % 2 == 0 else ds[2:]
        a, b = tools.random_noisy(y, bank, M=8)
        n_hat = net(a)
        loss = model.zsn2n_cross_loss(net, d1, d2) + model.dual_band_freq_loss(a - n_hat, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        step = st + 1
        if step % 10 == 0 or step == 1:
            value = float(loss.detach())
            require(math.isfinite(value), "Non-finite training loss")
            tick("training", step, elapsed(), loss=value)
        if step % 100 == 0:
            temp = checkpoint.with_suffix(".pt.tmp")
            torch.save(dict(task=task, step=step, network=net.state_dict(),
                            optimizer=opt.state_dict(), scheduler=sch.state_dict(),
                            rng=torch.get_rng_state(), bank=bank, bank_seconds=bank_seconds,
                            elapsed=elapsed()), temp)
            temp.replace(checkpoint)
    net.eval()
    with torch.no_grad():
        pred = (y - net(y)).clamp(0, 1)[0].contiguous().numpy()
    check_prediction(pred)
    return pred, elapsed(), bank_seconds


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.json"
    checkpoint = out / "checkpoint.pt"
    status = dict(state="building_bank", done=0, total=TOTAL, steps=STEPS, device="cpu",
                  dataset=None, job=None, image=None, seed=None, step=0, eta_seconds=None)

    def update(**fields):
        status.update(fields, updated=time.time())
        publish_json(progress, status)

    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        upstream = args.paper.resolve() / "papers" / "ZS-HPD" / "upstream"
        sys.path.insert(0, str(upstream))
        import model
        import tools
        sources = {f: digest((upstream / f).read_bytes()) for f in ("tools.py", "model.py")}
        with zipfile.ZipFile(args.inputs) as z:
            queue = list(tasks(json.loads(z.read("manifest.json"))))
            require(len(queue) == TOTAL, "Invalid workload")
            for task in queue:
                task.update(device="cpu", torch=str(torch.__version__), sources=sources)
            timings, pending = [], []
            for task in queue:
                sec = completed(prediction_path(out, task), task)
                if sec is None:
                    pending.append(task)
                else:
                    timings.append(sec)
            status["done"] = len(timings)
            resume = None
            if checkpoint.is_file():
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                require(saved["task"] in queue and 0 < saved["step"] <= STEPS, "Bad checkpoint")
                if saved["task"] in pending:
                    require(saved["task"] == pending[0], "Unexpected pending checkpoint")
                    resume = saved
                del saved

            def tick(state, step, seconds, loss=None):
                n = len(timings)
                mean = sum(timings)/n if n else None
                if step >= 10:
                    # Bank construction is a fixed cost. Do not multiply it by 1500.
                    bank = status.get("bank_elapsed", 0)
                    current = bank + max(0, seconds-bank)*STEPS/step
                    mean = mean or current
                else:
                    current = mean
                eta = None if mean is None else round(mean*(TOTAL-n-1) + max(0,current-seconds))
                update(state=state, done=n, step=step, eta_seconds=eta,
                       elapsed=seconds, loss=loss)

            for task in pending[:args.limit]:
                status.update({k:task[k] for k in ("dataset","job","image","seed")})
                status.update(step=0, bank_elapsed=resume["bank_seconds"] if resume else 0)
                y = torch.from_numpy(noisy(z, task))
                def observe(state, step, seconds, loss=None):
                    if state == "training" and step == 0:
                        status["bank_elapsed"] = seconds
                    tick(state, step, seconds, loss)
                arr, sec, bank_sec = train(torch, model, tools, task, y, checkpoint, resume, observe)
                resume = None
                dest = prediction_path(out, task)
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                raw = buf.getvalue()
                publish(dest, raw)
                publish_json(dest.with_suffix(".json"), dict(task, seconds=sec, bank_seconds=bank_sec,
                             sha256=digest(raw), finished=time.time()))
                timings.append(completed(dest, task))
                checkpoint.unlink(missing_ok=True)
                update(done=len(timings), step=STEPS,
                       eta_seconds=round(sum(timings)/len(timings)*(TOTAL-len(timings))))
                print(f"{len(timings)}/{TOTAL} {dest} {sec:.1f}s", flush=True)
        full = len(timings) == TOTAL
        update(state="completed" if full else "paused", done=len(timings),
               step=STEPS if timings else 0, eta_seconds=0 if full else None)
    except Exception as error:
        update(state="failed", error=f"{type(error).__name__}: {error}", eta_seconds=None)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--limit", type=int, help="Maximum number of new 1500-step runs for testing")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)
