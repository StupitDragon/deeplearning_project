"""Serve only the pre-built V1 experiment archive, with resumable downloads."""
import os
import re
from pathlib import Path

ROUTE = '/api/innovation/download'
ARCHIVE = Path(__file__).resolve().parent / 'downloads' / 'ZS-HPD-innovation-v1.zip'


def byte_range(value, size):
    match = re.fullmatch(r'bytes=([0-9]{0,20})-([0-9]{0,20})', value.strip(), re.I)
    if not match:
        raise ValueError
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(size - 1, int(last)) if last else size - 1
    else:
        start, end = max(0, size - int(last)), size - 1
    if start > end:
        raise ValueError
    return start, end


def download(handler):
    if ARCHIVE.is_symlink() or not ARCHIVE.is_file():
        handler.send_error(404, 'Experiment archive unavailable')
        return
    with ARCHIVE.open('rb') as source:
        info = os.fstat(source.fileno())
        size = info.st_size
        etag = f'"{info.st_mtime_ns:x}-{size:x}"'
        modified = handler.date_time_string(info.st_mtime)
        requested = handler.headers.get('Range') if handler.command == 'GET' else None
        if handler.headers.get('If-Range') not in (None, etag, modified):
            requested = None
        start, end = 0, size - 1
        if requested:
            try:
                start, end = byte_range(requested, size)
            except ValueError:
                handler.send_response(416)
                handler.send_header('Content-Range', f'bytes */{size}')
                handler.send_header('Content-Length', '0')
                handler.end_headers()
                return
        handler.send_response(206 if requested else 200)
        if requested:
            handler.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        handler.send_header('Content-Type', 'application/zip')
        handler.send_header('Content-Disposition', f'attachment; filename="{ARCHIVE.name}"')
        handler.send_header('Accept-Ranges', 'bytes')
        handler.send_header('ETag', etag)
        handler.send_header('Last-Modified', modified)
        handler.send_header('Cache-Control', 'private, no-cache')
        handler.send_header('X-Content-Type-Options', 'nosniff')
        handler.send_header('X-Robots-Tag', 'noindex')
        remaining = end - start + 1
        handler.send_header('Content-Length', str(remaining))
        handler.end_headers()
        if handler.command == 'HEAD':
            return
        source.seek(start)
        handler.connection.settimeout(90)
        try:
            while remaining:
                block = source.read(min(remaining, 256 * 1024))
                if not block:
                    break
                handler.wfile.write(block)
                remaining -= len(block)
        except (ConnectionError, TimeoutError):
            return
