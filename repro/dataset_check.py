"""Reject resized mirrors before a Kodak benchmark starts."""
import struct
from pathlib import Path

def validate_kodak_dimensions(path):
    with Path(path).open('rb') as f:
        header = f.read(24)
    if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError(f'Invalid PNG: {path}')
    size = struct.unpack('>II', header[16:24])
    if size not in ((768,512),(512,768)):
        raise ValueError(f'Kodak original dimensions required, got {size}: {path}')
    return size
