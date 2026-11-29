#!/usr/bin/env python3
"""Fetch the three demo slides, two smoke slides, or the official CAMELYON16 test set."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
BASE = 'https://camelyon-dataset.s3.us-west-2.amazonaws.com/'
MIRROR_MANIFEST = HERE.parents[1] / 'code/legacy_repo/examples/camelyon16_full_manifest.json'
PREFIX = 'CAMELYON16/'
SMOKE_SLIDES = {'test_001.tif', 'test_003.tif'}


def list_files(scope):
    if scope == 'demo':
        manifest = json.loads((HERE / 'slides/manifest.json').read_text(encoding='utf-8'))
        return [(row['file'], 'images/' + row['file'], row['bytes'], 'sha256', row['sha256'])
                for row in manifest['slides']]

    manifest = json.loads(MIRROR_MANIFEST.read_text(encoding='utf-8'))
    files = []
    for row in manifest['files']:
        source = row['key'].removeprefix(PREFIX)
        choice = source in {'license.txt', 'evaluation/reference.csv'}
        if source.startswith('images/') and re.fullmatch(r'test_\d{3}\.tif', Path(source).name):
            choice = scope == 'test' or Path(source).name in SMOKE_SLIDES
        elif source.startswith('masks/') and re.fullmatch(r'test_\d{3}_mask\.tif', Path(source).name):
            choice = scope == 'test' or Path(source).name == 'test_001_mask.tif'
        if choice:
            if not row['md5']:
                raise ValueError(f'Missing public checksum for {source}.')
            files.append((source, source, row['size'], 'md5', row['md5']))
    return files


def digest_file(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open('rb') as handle:
        while chunk := handle.read(4 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(path, source, size, algorithm, checksum):
    if path.is_file():
        if path.stat().st_size == size and digest_file(path, algorithm) == checksum:
            print(f'  Verified existing {path.name}.', flush=True)
            return
        raise ValueError(f'{path} exists with different bytes. Move it aside before downloading.')

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    if partial.exists():
        raise FileExistsError(f'{partial} exists. Confirm its previous download has stopped and remove that partial file.')
    if shutil.disk_usage(path.parent).free < size:
        raise ValueError(f'Insufficient disk space for {path}.')
    digest = hashlib.new(algorithm)
    written = 0
    next_update = 128 * 1024**2
    with partial.open('xb') as handle:
        try:
            with urlopen(BASE + quote(PREFIX + source), timeout=120) as reply:
                while chunk := reply.read(4 * 1024**2):
                    written += len(chunk)
                    if written > size:
                        raise ValueError(f'{source} exceeds the published size.')
                    handle.write(chunk)
                    digest.update(chunk)
                    if written >= next_update:
                        print(f'  {written / 1024**2:.0f}/{size / 1024**2:.0f} MiB', flush=True)
                        next_update += 128 * 1024**2
            if written != size or digest.hexdigest() != checksum:
                raise ValueError(f'Size or checksum mismatch for {source}.')
            handle.close()
            partial.replace(path)
        finally:
            handle.close()
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('demo', 'smoke', 'test'), default='demo')
    parser.add_argument('--dest', type=Path, help='Destination folder. Required for smoke and test data.')
    parser.add_argument('--plan', action='store_true', help='List sizes without downloading.')
    args = parser.parse_args()
    if args.scope != 'demo' and args.dest is None:
        parser.error('--dest is required for the smoke and test sets.')
    dest = (args.dest or HERE / 'slides').expanduser().resolve()
    try:
        files = list_files(args.scope)
        print(f'{len(files)} files, {sum(row[2] for row in files) / 1024**3:.2f} GiB, destination {dest}.', flush=True)
        for i, (relative, source, size, algorithm, checksum) in enumerate(files, 1):
            print(f'[{i}/{len(files)}] {relative} ({size / 1024**2:.2f} MiB)', flush=True)
            if not args.plan:
                fetch(dest / relative, source, size, algorithm, checksum)
    except KeyboardInterrupt:
        raise SystemExit('Download interrupted. Rerun to keep completed, verified files.') from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
