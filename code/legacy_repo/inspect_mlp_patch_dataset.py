#!/usr/bin/env python3
"""Inspect the sampled CAMELYON16 MLP patch dataset, with optional crop export."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openslide

from patch_fraction_regression import read_cache


def export_crops(data, output, row, arrays, patch_size, limit):
    output.mkdir(parents=True, exist_ok=False)
    with openslide.OpenSlide(str(data / 'images' / row['image'])) as slide, (
        output / 'patches.csv'
    ).open('w', newline='', encoding='utf-8') as index:
        writer = csv.writer(index)
        writer.writerow(('crop', 'level0_x', 'level0_y', 'tumor_mask_fraction'))
        for i, ((x, y), fraction) in enumerate(zip(arrays['xy'][:limit], arrays['fraction'][:limit], strict=True)):
            name = f'crop_{i + 1:04d}.png'
            slide.read_region((int(x), int(y)), 0, (patch_size, patch_size)).convert('RGB').save(output / name)
            writer.writerow((name, x, y, float(fraction)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True, help='Output of patch_fraction_regression.py prepare.')
    parser.add_argument('--slide', help='Optional slide stem or filename from the split manifest.')
    parser.add_argument('--export-dir', type=Path, help='New folder for crop images and their index. Requires --slide.')
    parser.add_argument('--limit', type=int, default=8, help='Maximum crops to export in saved order.')
    args = parser.parse_args()
    if args.limit < 1 or (args.export_dir is not None and not args.slide):
        parser.error('Use a positive --limit and supply --slide with --export-dir.')

    cache = SimpleNamespace(output=args.cache.expanduser().resolve())
    manifest = json.loads((cache.output / 'manifest.json').read_text(encoding='utf-8'))
    rows = manifest['slides']
    if args.slide:
        name = Path(args.slide).stem
        rows = [row for row in rows if Path(row['image']).stem == name]
        if not rows:
            parser.error(f'{name} is absent from the patch dataset.')

    slides, crops, overlap, missing = Counter(), Counter(), Counter(), []
    for row in rows:
        split = row['split']
        slides[split] += 1
        arrays = read_cache(cache, row, manifest)
        if arrays is None:
            missing.append(row['image'])
            continue
        crops[split] += len(arrays['fraction'])
        overlap[split] += int(np.count_nonzero(arrays['fraction'] > 0))
        if args.export_dir is not None:
            export_crops(Path(manifest['config']['data']), args.export_dir.expanduser(), row, arrays,
                         manifest['config']['patch_size'], args.limit)

    print(json.dumps({'slides': dict(slides), 'cached_patches': dict(crops),
                      'tumor_mask_overlapping_patches': dict(overlap), 'missing_slide_caches': missing}, indent=2))


if __name__ == '__main__':
    main()
