"""Check the extracted ZS-HPD release without installing dependencies."""
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = ROOT / 'SHA256SUMS'
    if not manifest.is_file():
        raise SystemExit('No SHA256SUMS. Extract the full dashboard release first.')
    records = manifest.read_text(encoding='utf-8').splitlines()
    if not records:
        raise SystemExit('Empty SHA256SUMS')
    errors = 0
    for record in records:
        expected, name = record.split('  ', 1)
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or path.is_symlink()
                or not path.is_file() or checksum(path) != expected):
            print(f'Missing or changed: {name}')
            errors += 1
    if errors:
        raise SystemExit(f'Failed to verify {errors} file(s).')
    print(f'OK: verified {len(records)} files.')


if __name__ == '__main__':
    main()
