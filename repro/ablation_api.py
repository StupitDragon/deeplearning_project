"""The ablation dashboard exposes aggregate scores and approved exports only."""
import gzip
import json
import time

FILES = {"matrix.csv": "text/csv", "per_image.csv": "text/csv",
         "single_seed.csv": "text/csv", "psnr.svg": "image/svg+xml",
         "ssim.svg": "image/svg+xml", "results.zip": "application/zip"}
PROGRESS = ("state","step","steps","done","total","job","dataset","image","seed",
            "device","updated","eta_seconds","loss","elapsed")


def status(root):
    out = root/"ablation-results"
    summary = out/"summary.json"
    data = json.loads(summary.read_bytes()) if summary.is_file() else dict(
        state="preparing",matrix=[],single=[],completed_groups=0,paired=0,expected=504)
    p = root/"ablation-orig"/"progress.json"
    training = json.loads(p.read_bytes()) if p.is_file() else {}
    data["training"] = {k:training[k] for k in PROGRESS if k in training}
    data["now"] = time.time()
    data["verified"] = (out/"verified.done").is_file()
    if (out/"failure.json").is_file():
        data["state"] = "score_error"
    elif training.get("state") == "failed":
        data["state"] = "train_error"
    elif data["state"] == "completed" and not data["verified"]:
        data["state"] = "verifying"
    elif training.get("state") in ("training", "building_bank") and data["now"]-training["updated"]>300:
        data["state"] = "stale"
    return data


def respond(handler, root, route):
    headers = {"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff",
               "Vary":"Accept-Encoding"}
    if route == "/api/ablation":
        mime = "application/json"
        body = json.dumps(status(root), separators=(",",":"), allow_nan=False).encode()
    else:
        if route in ("/ablation", "/ablation/", "/ablation.js"):
            js = route.endswith(".js")
            mime = "text/javascript" if js else "text/html"
            path = root/("ablation.js" if js else "ablation.html")
        else:
            name = route.removeprefix("/api/ablation/")
            if name not in FILES:
                return handler.send_error(404)
            mime = FILES[name]
            path = root/"ablation-results"/name
            headers["Content-Disposition"] = f'attachment; filename="zs-hpd-ablation-{name}"'
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            return handler.send_error(404)
        body = path.read_bytes()
    if mime != "application/zip":
        mime += "; charset=utf-8"
        if "gzip" in handler.headers.get("Accept-Encoding","") and len(body)>1024:
            headers["Content-Encoding"] = "gzip"
            body = gzip.compress(body, compresslevel=4)
    handler.send_response(200)
    handler.send_header("Content-Type", mime)
    handler.send_header("Content-Length", str(len(body)))
    for k, v in headers.items():
        handler.send_header(k, v)
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)
