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
        self.do_GET()

    def send_json(self, obj):
        data = json.dumps(clean(obj), ensure_ascii=False, allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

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
            return self.send_json(payload(RUNS))
        if route == '/api/status':
            jobs = []
            for p in sorted(RUNS.glob('*/status.json')):
                try:
                    s = json.loads(p.read_bytes())
                    if s.get('kind')=='innovation':continue
                    s['id'] = p.parent.name
                    s['metrics'] = read_records(p.parent / 'metrics.jsonl')
                    summary = p.parent / 'summary.json'
                    s['summary'] = json.loads(summary.read_bytes()) if summary.exists() else []
                    jobs.append(s)
                except (OSError, json.JSONDecodeError):
                    continue
            return self.send_json({'jobs': jobs})
        if route == '/':
            self.path = '/dashboard.html'
        elif route in ('/innovation','/innovation/'):
            self.path='/innovation.html'
        elif route in ('/comparison.js','/innovation.js'):
            pass
        elif not route.startswith('/runs/') or not route.endswith(('.png', '.svg')):
            self.send_error(404)
            return
        if self.command == 'HEAD':
            return super().do_HEAD()
        super().do_GET()

    def end_headers(self):
        if self.path.split('?')[0].endswith('.png') and '?' in self.path:
            self.send_header('Cache-Control', 'public, max-age=31536000, immutable')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(403)

    def translate_path(self, path):
        resolved = Path(super().translate_path(path)).resolve()
        base = RUNS if path.startswith('/runs/') else ROOT
        if not resolved.is_relative_to(base) or not resolved.is_relative_to(ROOT):
            return str(ROOT / '__forbidden__')
        return str(resolved)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=6666)
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        host = '127.0.0.1' if args.host == '0.0.0.0' else args.host
        url = f'http://{host}:{server.server_port}/'
        print(f'ZS-HPD  {url}  (Ctrl+C to stop)', flush=True)
        if args.open_browser:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
