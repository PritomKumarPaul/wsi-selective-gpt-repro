#!/usr/bin/env python3
"""Requery GPT with a generic prompt and the exact archived MedPsy or MedGemma crops."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
from types import SimpleNamespace

from gpt_requests import (
    CROP_IDS_GPT_PROMPT, EXPLANATION_FORMAT, IMAGE_SIDE, PATCH_IDS, PATCH_SIZE,
    dry_run, prepare_content, report_gpt, run_gpt,
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_reference(data):
    with (data / 'evaluation/reference.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = [(row['image'], row['type']) for row in csv.DictReader(handle)
                if re.fullmatch(r'test_\d{3}\.tif', row['image'])]
    if len({name for name, _ in rows}) != 129 or Counter(label for _, label in rows) != {'normal': 80, 'tumor': 49}:
        raise ValueError('Expected the official reference CSV with 129 distinct test slides.')
    return {Path(name).stem: (name, truth) for name, truth in sorted(rows)}


def load_medpsy(ranked_csv, saved, reference):
    ranked_sha256 = hashlib.sha256(ranked_csv.read_bytes()).hexdigest()
    if ranked_sha256 != saved['ranked_patches_sha256']:
        raise ValueError('The selected crop CSV differs from the original GPT run.')
    if saved['patch_detail'] != 'high':
        raise ValueError('Unexpected image detail in the original MedPsy run.')

    rows = defaultdict(list)
    with ranked_csv.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            rows[row['slide']].append(row)
    if rows.keys() != reference.keys():
        raise ValueError('The crop CSV and official test slide IDs differ.')

    patches = {}
    for stem, ranked in rows.items():
        ordered = sorted(ranked, key=lambda row: int(row['rank']))
        if ([int(row['rank']) for row in ordered] != list(range(1, len(PATCH_IDS) + 1))
                or any(row['truth'] != reference[stem][1] for row in ordered)):
            raise ValueError(f'Invalid archived crop order or labels for {stem}.')
        patches[stem] = ordered
    return patches, {'protocol': 'archived_medpsy_crop_ids_only_v1',
                     'ranked_patches_sha256': ranked_sha256, 'image_labels': 'P1 through P8 only'}


def load_medgemma(folder, saved, reference):
    run = read_json(folder / 'run.json')
    labels = {case['stem']: case['truth'] for case in run['cases']}
    if (run.get('evaluation_partition') != 'official_test' or run.get('gpt_policy') != 'always'
            or run['question'] != saved['question'] or len(run['cases']) != len(reference)
            or labels != {stem: truth for stem, (_, truth) in reference.items()}):
        raise ValueError('Expected the original all-GPT MedGemma official test retrieval.')

    digest = hashlib.sha256()
    patches = {}
    for stem, truth in labels.items():
        raw = (folder / f'{stem}_local.json').read_bytes()
        digest.update(raw)
        row = json.loads(raw)
        if row['slide'] != stem or row['truth'] != truth:
            raise ValueError(f'Invalid MedGemma retrieval labels for {stem}.')
        patches[stem] = row['patches']
    if digest.hexdigest() != saved['local_result_sha256']:
        raise ValueError('The MedGemma retrieval records differ from the original GPT run.')
    return patches, {'protocol': 'archived_medgemma_crop_ids_only_v1',
                     'local_result_sha256': digest.hexdigest(), 'image_labels': 'IDs of the supplied crops only'}


def load_archive(data, baseline, *, ranked_csv=None, medgemma_run=None):
    saved = read_json(baseline / 'run.json')
    if saved['format'] != EXPLANATION_FORMAT:
        raise ValueError('Unexpected response schema in the original GPT run.')
    reference = read_reference(data)
    if medgemma_run is None:
        patches, source = load_medpsy(ranked_csv, saved, reference)
    else:
        patches, source = load_medgemma(medgemma_run, saved, reference)

    cases, local = [], {}
    for stem, (name, truth) in reference.items():
        image = data / 'images' / name
        if not image.is_file():
            raise FileNotFoundError(image)
        selected = [
            {key: int(row[key]) for key in ('level0_x', 'level0_y', 'level0_patch_size')}
            | {'tumor_mask_fraction': float(row['tumor_mask_fraction'])}
            for row in patches[stem]
        ]
        if (not 1 <= len(selected) <= len(PATCH_IDS)
                or len({(crop['level0_x'], crop['level0_y']) for crop in selected}) != len(selected)
                or any(crop['level0_patch_size'] != PATCH_SIZE
                       or not 0 <= crop['tumor_mask_fraction'] <= 1 for crop in selected)):
            raise ValueError(f'Invalid archived crop coordinates for {stem}.')
        ids = PATCH_IDS[:len(selected)]
        original = read_json(baseline / 'responses' / f'{stem}.json')
        images = original['images']
        if (original['slide'] != stem or original['truth'] != truth or original['status'] != 'OK'
                or [item['id'] for item in images] != ids
                or any(item['size'] != [IMAGE_SIDE, IMAGE_SIDE] for item in images)):
            raise ValueError(f'Original request metadata does not match slide {stem}.')
        cases.append({'stem': stem, 'truth': truth, 'image': str(image), 'patches': selected,
                      'archived_images': images, 'citation_ids': ids})
        local[stem] = {'patches': selected, 'top_hits': sum(p['tumor_mask_fraction'] > 0 for p in selected),
                       'cache_hit': False, 'local_seconds': 0.0}

    config = {key: saved[key] for key in ('model', 'question', 'format', 'max_output_tokens', 'reasoning_effort', 'store')}
    config.update(source, prompt=CROP_IDS_GPT_PROMPT, archived_image_hashes_sha256=hashlib.sha256(
        json.dumps([case['archived_images'] for case in cases], sort_keys=True).encode()).hexdigest())
    return cases, local, config


def verified_content(case, question, prompt):
    content, images = prepare_content(case, question, prompt, include_cues=False)
    if images != case['archived_images']:
        raise RuntimeError(f'{case["stem"]}: regenerated JPEGs differ from the original request. Stopped before sending.')
    return content, images


def smoke_cases(cases):
    selected = [next(case for case in cases if case['truth'] == label) for label in ('normal', 'tumor')]
    shortest = min(cases, key=lambda case: len(case['patches']))
    if len(shortest['patches']) < len(PATCH_IDS) and shortest not in selected:
        selected.append(shortest)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='CAMELYON16 root with images and evaluation/reference.csv.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ranked-patches', type=Path, help='Archived top8_patches.csv from MedPsy retrieval.')
    source.add_argument('--medgemma-run', type=Path, help='Archived MedGemma test directory containing retrieval and GPT records.')
    parser.add_argument('--baseline-gpt', type=Path, help='Original MedPsy patches-only GPT output with request metadata.')
    parser.add_argument('--output', type=Path, required=True, help='Separate output directory for the new results.')
    parser.add_argument('--budget-usd', type=float, default=0.60, help='Estimated GPT budget in USD.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-test', action='store_true', help='Verify example slide packets offline.')
    mode.add_argument('--gpt', action='store_true', help='Make one new GPT call per official test slide.')
    args = parser.parse_args()
    if not isfinite(args.budget_usd) or args.budget_usd <= 0:
        parser.error('--budget-usd must be positive and finite.')
    if (args.ranked_patches is not None) != (args.baseline_gpt is not None):
        parser.error('--ranked-patches and --baseline-gpt must be supplied together.')

    try:
        output = args.output.resolve()
        baseline = (args.baseline_gpt or args.medgemma_run / 'gpt').resolve()
        if output == baseline.parent or baseline.parent in output.parents:
            raise ValueError('Choose an output directory outside the original experiment.')
        cases, local, config = load_archive(args.data.resolve(), baseline, ranked_csv=args.ranked_patches,
                                            medgemma_run=args.medgemma_run)
        output.mkdir(parents=True, exist_ok=True)
        counts = Counter(len(case['patches']) for case in cases)
        print(f'Loaded {len(cases)} official slides. Crop counts: {dict(sorted(counts.items()))}.', flush=True)
        if args.smoke_test:
            dry_run(config, output, prepare_content=verified_content, selected=smoke_cases(cases))
        else:
            def summarize(folder, records, planned):
                return report_gpt(folder, records, planned, local, {})

            run_gpt(SimpleNamespace(output=output / 'gpt', budget_usd=args.budget_usd),
                    cases, config, api_key=os.getenv('OPENAI_API_KEY') or None, prepare_content=verified_content,
                    save_report=summarize, continue_on_case_error=True)
    except KeyboardInterrupt:
        raise SystemExit('Interrupted. Completed responses are saved.') from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
