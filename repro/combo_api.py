"""Read-only routes for the paired experiment. No directory indexing."""
import gzip
import json
import re

IMAGE = re.compile(r'/api/combo/(previews/(?:kodak|mcmaster)/[gp](?:10|25|50)/'
                   r'(?:kodim|McM)[0-9]{2}/(?:clean|noisy|baseline|consensus|combo|notes)\.(?:png|webp))')
REPORTS = ('per_image.csv', 'matrix.csv', 'notes_per_image.csv', 'notes_matrix.csv')


def dashboard_data(results):
    summary = results / 'summary.json'
    progress = results / 'progress.json'
    if summary.is_file():
        data = json.loads(summary.read_bytes())
        if data.get('stage') == 'paired':
            transfer = results.parent.parent / 'combo-transfer'
            incoming = transfer / 'combo-inputs.zip'
            if incoming.is_file():
                prefix = size = incoming.stat().st_size
                # Parallel SFTP chunks are joined only after verifying the entire ZIP.
                # Count disjoint bytes, including during a change back to a single stream.
                for offset, end in ((334,382*2**20),(382,430*2**20),(430,500892698)):
                    chunk = transfer / f'combo-inputs.{offset}'
                    start = offset*2**20
                    if prefix < end and chunk.is_file():
                        size += max(0, min(end,start+chunk.stat().st_size)-max(start,prefix))
                data['transfer'] = min(100, size*100//500892698)
            active = results.parent / 'combo-compute' / 'progress.json'
            if active.is_file():
                data['checked'] = json.loads(active.read_bytes())['processed']
        # Derived per-row fields are identical across the UI and CSVs.
        for row in data['rows']:
            for key in ('baseline_preview_note', 'policy'):
                row.pop(key, None)
            for key, value in list(row.items()):
                if isinstance(value, float):
                    row[key] = round(value, 7)
        return data
    if progress.is_file():
        return json.loads(progress.read_bytes())
    return dict(state='preparing', processed=0, total=252, groups=0)


def respond(handler, root, route):
    results = root / 'combo-results'
    headers = {'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'}
    path = None
    if route == '/api/combo':
        mime = 'application/json; charset=utf-8'
        body = json.dumps(dashboard_data(results), allow_nan=False, separators=(',',':')).encode()
        headers['Cache-Control'] = 'no-store'
    elif route in ('/combo','/combo/','/combo.js'):
        js = route == '/combo.js'
        path = root / ('combo.js' if js else 'combo.html')
        mime = ('text/javascript' if js else 'text/html')+'; charset=utf-8'
    elif route.removeprefix('/api/combo/') in REPORTS:
        filename = route.rsplit('/',1)[1]
        path = results / filename
        mime = 'text/csv; charset=utf-8'
        headers['Content-Disposition'] = 'attachment; filename="zs-hpd-'+filename+'"'
    elif match := IMAGE.fullmatch(route):
        path = results / match[1]
        mime = 'image/'+path.suffix[1:]
        headers['Cache-Control'] = 'private, max-age=86400'
    else:
        return handler.send_error(404)
    if path is not None:
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            return handler.send_error(404)
        body = path.read_bytes()
    if not mime.startswith('image/'):
        headers['Vary']='Accept-Encoding'
        if 'gzip' in handler.headers.get('Accept-Encoding','') and len(body)>1024:
            body=gzip.compress(body,compresslevel=4)
            headers['Content-Encoding']='gzip'
    handler.send_response(200)
    handler.send_header('Content-Type',mime)
    handler.send_header('Content-Length',str(len(body)))
    for name,value in headers.items():
        handler.send_header(name,value)
    handler.end_headers()
    if handler.command != 'HEAD':
        handler.wfile.write(body)
