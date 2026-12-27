"""Read-only, dependency-free training dashboard."""
import json
import math
import os
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from innovation_download import ROUTE, download

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'

def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value

def write_status(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def read_records(path):
    try:
        lines = Path(path).read_text(encoding='utf-8').splitlines()
    except FileNotFoundError:
        return []
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return result

class Handler(SimpleHTTPRequestHandler):
    def do_HEAD(self):
        route = self.path.split('?')[0]
        if route in ('/ablation','/ablation/','/ablation.js','/api/ablation') or route.startswith('/api/ablation/'):
            from ablation_api import respond
            return respond(self, ROOT, route)
        if route in ('/combo','/combo/','/combo.js','/api/combo') or route.startswith('/api/combo/'):
            from combo_api import respond
            return respond(self, ROOT, route)
        if self.path.split('?')[0] == ROUTE:
            return download(self)
        super().do_HEAD()

    def do_GET(self):
        route = self.path.split('?')[0]
        if route in ('/ablation','/ablation/','/ablation.js','/api/ablation') or route.startswith('/api/ablation/'):
            from ablation_api import respond
            return respond(self, ROOT, route)
        if route in ('/combo','/combo/','/combo.js','/api/combo') or route.startswith('/api/combo/'):
            from combo_api import respond
            return respond(self, ROOT, route)
        if route == ROUTE:
            return download(self)
        if route == '/api/innovation':
            from innovation_api import payload
            data=json.dumps(clean(payload(RUNS)),ensure_ascii=False,allow_nan=False).encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(data)
            return
        if route == '/api/status':
            jobs = []
            for p in sorted(RUNS.glob('*/status.json')):
                try:
                    s = json.loads(p.read_text())
                    if s.get('kind')=='innovation':continue
                    s['id'] = p.parent.name
                    s['metrics'] = read_records(p.parent / 'metrics.jsonl')
                    summary = p.parent / 'summary.json'
                    s['summary'] = json.loads(summary.read_text()) if summary.exists() else []
                    jobs.append(s)
                except (OSError, json.JSONDecodeError):
                    continue
            data = json.dumps({'jobs': jobs}, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
            return
        if route == '/':
            self.path = '/dashboard.html'
        elif route in ('/innovation','/innovation/'):
            self.path='/innovation.html'
        elif route in ('/comparison.js','/innovation.js'):
            pass
        elif not route.startswith('/runs/') or not route.endswith(('.png', '.svg')):
            self.send_error(404)
            return
        super().do_GET()

    def end_headers(self):
        if self.path.split('?')[0].endswith('.png') and '?' in self.path:
            self.send_header('Cache-Control', 'public, max-age=31536000, immutable')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(403)

    def translate_path(self, path):
        resolved = Path(super().translate_path(path)).resolve()
        if not resolved.is_relative_to(ROOT):
            return str(ROOT / '__forbidden__')
        return str(resolved)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6666)
    args = parser.parse_args()
    os.chdir(ROOT)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()
