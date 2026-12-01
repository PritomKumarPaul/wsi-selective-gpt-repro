#!/usr/bin/env python3
"""Rebuild and evaluate either patches-only training-free pipeline on CAMELYON16."""

import argparse
from collections import Counter
import csv
import fcntl
from functools import partial
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import openslide

from gpt_requests import (
    CROP_IDS_GPT_PROMPT,
    EXPLANATION_FORMAT, GPT_PROMPT, IMAGE_SIDE, MODEL, PATCH_IDS, PATCH_SIZE, atomic_json,
    dry_run, prepare_content, report_gpt, run_gpt,
)
from medgemma_planner import MedGemmaPlanner, NoUsableCues, choose_patches, plan_hints

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / 'deployment' / 'medpsy_wsi_laptop_demo'
sys.path.insert(0, str(DEMO))
from wsi_demo import (  # Import the same sampler, encoder, and MedPsy ranker as the laptop demo.
    CANDIDATE_CAP, QUESTION, encode_patches, generate_cues, load_conch, normalize,
    rank_patches, sample_candidates, select_backend, torch,
)

MODEL_DIRS = {'medpsy': 'medpsy-1.7b', 'medgemma': 'medgemma-1.5-4b-it'}
MEDPSY_CANDIDATE_CAP = 500


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def model_identity(path):
    if not (path / 'config.json').is_file():
        raise FileNotFoundError(f'Model configuration missing at {path}. Run prepare_models.py first.')
    # Include weight identities so an edited or replaced local checkpoint invalidates caches.
    weights = sorted(path.glob('*.safetensors'))
    if not weights:
        raise FileNotFoundError(f'Model weights missing at {path}. Run prepare_models.py first.')
    return {'config_sha256': hashlib.sha256((path / 'config.json').read_bytes()).hexdigest(),
            'weights': [file_identity(weight) for weight in weights]}


def load_cases(data, smoke):
    with (data / 'evaluation/reference.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = sorted((row['image'], row['type']) for row in csv.DictReader(handle)
                      if re.fullmatch(r'test_\d{3}\.tif', row['image']))
    if len({name for name, _ in rows}) != 129 or Counter(label for _, label in rows) != {'normal': 80, 'tumor': 49}:
        raise ValueError('Expected the official test reference CSV with 129 slides (80 normal, 49 tumor).')
    if smoke:
        rows = [next(row for row in rows if row[1] == label) for label in ('normal', 'tumor')]
    cases = []
    for name, label in rows:
        image = data / 'images' / name
        stem = image.stem
        mask = data / 'masks' / f'{stem}_mask.tif' if label == 'tumor' else None
        cases.append({'stem': stem, 'truth': label, 'image': str(image), 'image_identity': file_identity(image),
                      'mask_identity': file_identity(mask) if mask is not None else None})
    return cases


def candidate_features(slide, case, encoder, device, args, model_stamp):
    started = perf_counter()
    path = args.cache / f'{case["stem"]}.npz'
    signature = {'slide': case['image_identity'], 'model': model_stamp, 'patch_size': PATCH_SIZE,
                 'sampler': 'one_grid_50pct_spatial_v1', 'candidate_cap': args.candidate_cap, 'dtype': 'W8A8',
                 'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(device),
                 'batch_size': args.batch_size}
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            if json.loads(archive['signature'].item()) != signature:
                raise ValueError(f'Incompatible CONCH-Z cache at {path}. Choose another --cache path.')
            vectors, xy = archive['features'].astype(np.float32), archive['xy']
            eligible = int(archive['eligible'].item())
        cache_hit = True
    else:
        candidates, eligible = sample_candidates(slide, candidate_cap=args.candidate_cap)
        xy = np.asarray([(x, y) for x, y, _ in candidates], dtype=np.int64)
        vectors = encode_patches(slide, candidates, encoder, device, args.batch_size)
        with NamedTemporaryFile(dir=args.cache, suffix='.npz', delete=False) as handle:
            temp = Path(handle.name)
            try:
                np.savez_compressed(handle, signature=json.dumps(signature), xy=xy,
                                    features=vectors.astype(np.float16), eligible=eligible)
                handle.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        cache_hit = False
    if vectors.shape != (len(xy), 768) or xy.shape != (len(xy), 2) or not 0 < len(xy) <= args.candidate_cap:
        raise ValueError(f'{case["stem"]}: invalid CONCH-Z candidate dimensions.')
    return vectors, xy, eligible, cache_hit, perf_counter() - started


def encode_cues(encoder, device, cues):
    with torch.inference_mode():
        tokens = encoder.tokenizer(['H&E histology showing ' + cue for cue in cues]).to(device)
        return normalize(encoder.encode_text(tokens).float().cpu().numpy())


def mask_fractions(case, xy, dimensions):
    """Evaluate selected coordinates only after cue generation, sampling, and ranking."""
    if case['mask_identity'] is None:
        return [0.0] * len(xy)
    with openslide.OpenSlide(case['mask_identity'][0]) as mask:
        if mask.dimensions != dimensions:
            raise ValueError(f'{case["stem"]}: annotation dimensions differ from the WSI.')
        fractions = []
        for x, y in xy:
            crop = mask.read_region((int(x), int(y)), 0, (PATCH_SIZE, PATCH_SIZE)).convert('RGB')
            labels = np.asarray(crop)[:, :, 0]
            fractions.append(float(np.count_nonzero(labels == 2) / labels.size))
    return fractions


def retrieve(case, args, encoder, device, planner, shared, model_stamp):
    started = perf_counter()
    with openslide.OpenSlide(case['image']) as slide:
        if planner is not None:
            thumbnail = slide.get_thumbnail((IMAGE_SIDE, IMAGE_SIDE)).convert('RGB')
            cues = plan_hints(planner, thumbnail, args.output / 'local' / f'{case["stem"]}_planner_raw.json')
            queries = encode_cues(encoder, device, cues)
        else:
            cues, queries = shared
        vectors, xy, eligible, cache_hit, feature_seconds = candidate_features(
            slide, case, encoder, device, args, model_stamp)
        dimensions = slide.dimensions

    scores = normalize(vectors) @ queries.T
    if planner is not None:
        choices = [(index, cue) for index, cue, _ in choose_patches(scores)]
    else:
        choices = rank_patches(scores)
    local_seconds = perf_counter() - started
    fractions = mask_fractions(case, xy, dimensions)
    patches = []
    for index, cue in choices:
        x, y = map(int, xy[index])
        patches.append({'candidate_id': index, 'level0_x': x, 'level0_y': y, 'level0_patch_size': PATCH_SIZE,
                        'search_cue': cues[cue], 'cosine_similarity': float(scores[index, cue]),
                        'tumor_mask_fraction': fractions[index]})
    return {'slide': case['stem'], 'truth': case['truth'], 'cues': cues, 'patches': patches,
            'eligible_crops': eligible, 'candidates': len(xy), 'cache_hit': cache_hit,
            'pool_hits': sum(fraction > 0 for fraction in fractions),
            'top_hits': sum(patch['tumor_mask_fraction'] > 0 for patch in patches),
            'feature_seconds': feature_seconds, 'local_seconds': local_seconds,
            'mask_evaluation_seconds': perf_counter() - started - local_seconds}


def write_retrieval_summary(output, ranked, skips, planned, shared_timing):
    rows = [{key: value for key, value in row.items() if key not in ('patches', 'cues')}
            | {'patch_count': len(row['patches'])} for row in ranked.values()]
    positives = [row for row in rows if row['truth'] == 'tumor']
    atomic_json(output / 'retrieval_summary.json', {
        'planned_slides': planned, 'ranked_slides': len(rows), 'ranked_positive_slides': len(positives),
        'positive_slides_with_pool_hit': sum(row['pool_hits'] > 0 for row in positives),
        'positive_slides_with_top8_hit': sum(row['top_hits'] > 0 for row in positives),
        'skipped_slides': skips, 'setup_seconds_this_run': shared_timing, 'per_slide': rows,
    })
    if rows:
        tmp = output / 'retrieval_per_slide.csv.tmp'
        with tmp.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(output / 'retrieval_per_slide.csv')


def run(args):
    args.candidate_cap = MEDPSY_CANDIDATE_CAP if args.planner == 'medpsy' else CANDIDATE_CAP
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    args.cache = (args.cache or args.output / 'embeddings').resolve()
    args.planner_model = (args.planner_model or DEMO / 'models' / MODEL_DIRS[args.planner]).resolve()
    args.conch_model = args.conch_model.resolve()
    cases = load_cases(args.data, args.smoke_test)
    model_stamp = model_identity(args.conch_model)
    for path in (args.output, args.cache, args.output / 'local'):
        path.mkdir(parents=True, exist_ok=True)

    with (args.output / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        definition = {'protocol': 'camelyon16_patches_only_v1', 'cases': cases, 'planner': args.planner,
                      'planner_identity': model_identity(args.planner_model), 'conch_identity': model_stamp,
                      'device': args.device, 'cache': str(args.cache), 'batch_size': args.batch_size,
                      'smoke_test': args.smoke_test, 'gpt_model': MODEL, 'question': QUESTION,
                      'candidate_cap': args.candidate_cap}
        run_file = args.output / 'run.json'
        if run_file.is_file():
            saved_definition = read_json(run_file)
            # Runs recorded before caps were stored used the demo default.
            saved_definition.setdefault('candidate_cap', CANDIDATE_CAP)
            if saved_definition != definition:
                raise ValueError('This output contains a different run configuration. Choose a new --output.')
        atomic_json(run_file, definition)

        local_folder = args.output / 'local'
        ranked, skips = {}, {}
        device = encoder = planner = shared = None
        setup_seconds = 0.0
        for index, case in enumerate(cases, 1):
            name = case['stem']
            saved = local_folder / f'{name}.json'
            print(f'[{index}/{len(cases)}] {name}', flush=True)
            if saved.is_file():
                record = read_json(saved)
            else:
                if encoder is None:
                    started = perf_counter()
                    torch.set_num_threads(4)
                    device, _ = select_backend(args.device, 'quantized')
                    if args.planner == 'medpsy':
                        cues_file = args.output / 'medpsy_cues.json'
                        if cues_file.is_file():
                            cues = read_json(cues_file)
                        else:
                            cues, _ = generate_cues(args.planner_model, QUESTION, device, quantized=True)
                            if len(cues) != 5:
                                raise ValueError('MedPsy must return five distinct cues for this benchmark.')
                            atomic_json(cues_file, cues)
                        print('MedPsy cues: ' + ' | '.join(cues), flush=True)
                    else:
                        planner = MedGemmaPlanner(args.planner_model, device, torch)
                    encoder = load_conch(args.conch_model, device, quantized=True)
                    if args.planner == 'medpsy':
                        shared = cues, encode_cues(encoder, device, cues)
                    setup_seconds = perf_counter() - started
                try:
                    record = retrieve(case, args, encoder, device, planner, shared, model_stamp)
                except NoUsableCues as exc:
                    record = {'slide': name, 'reason': str(exc)}
                atomic_json(saved, record)

            if 'reason' in record:
                skips[name] = record
                print(f'  Skipped: {record["reason"]}', flush=True)
            else:
                ranked[name] = record
                print(f'  {record["candidates"]} candidates, {len(record["patches"])} selected, '
                      f'{record["top_hits"]} mask hits, cache hit={record["cache_hit"]}.', flush=True)
            write_retrieval_summary(args.output, ranked, skips, len(cases), setup_seconds)

        if args.smoke_test and len(ranked) != len(cases):
            raise ValueError('Smoke test needs usable cues and crops for both slides.')
        if not ranked:
            raise ValueError('No slides have a usable GPT packet.')
        if args.retrieval_only:
            return
        packets = [case | {'patches': ranked[case['stem']]['patches'],
                           'citation_ids': PATCH_IDS[:len(ranked[case['stem']]['patches'])]}
                   for case in cases if case['stem'] in ranked]
        gpt_prompt = GPT_PROMPT
        prepare_packet = prepare_content
        if args.gpt_prompt_style == 'crop-ids':
            gpt_prompt = CROP_IDS_GPT_PROMPT
            prepare_packet = partial(prepare_content, include_cues=False)
        config = {'model': MODEL, 'question': QUESTION, 'prompt': gpt_prompt, 'format': EXPLANATION_FORMAT,
                  'max_output_tokens': 256, 'reasoning_effort': 'none', 'store': False,
                  'retrieval_sha256': hashlib.sha256(json.dumps(ranked, sort_keys=True).encode()).hexdigest()}
        if args.smoke_test:
            dry_run(config, args.output, prepare_content=prepare_packet, selected=packets)
        else:
            def summarize(output, responses, _):
                return report_gpt(output, responses, len(cases), ranked, skips)

            run_gpt(SimpleNamespace(output=args.output / 'gpt', budget_usd=args.budget_usd),
                    packets, config, api_key=os.getenv('OPENAI_API_KEY') or None, prepare_content=prepare_packet,
                    save_report=summarize, continue_on_case_error=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--planner', choices=tuple(MODEL_DIRS), required=True)
    parser.add_argument('--data', type=Path, required=True, help='CAMELYON16 root with images, masks, and evaluation.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, help='Candidate embeddings directory. Use separate directories for different caps.')
    parser.add_argument('--gpt-prompt-style', choices=('original', 'crop-ids'), default='original',
                        help='Use the final generic GPT template with crop IDs and keep retrieval fixed.')
    parser.add_argument('--conch-model', type=Path, default=DEMO / 'models' / 'conch-z')
    parser.add_argument('--planner-model', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--budget-usd', type=float, default=0.60, help='Estimated GPT budget in USD.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke-test', action='store_true', help='Two slides with offline GPT payload validation.')
    mode.add_argument('--retrieval-only', action='store_true', help='Rank all 129 slides with zero GPT calls.')
    mode.add_argument('--gpt', action='store_true', help='Run or resume billable GPT requests on the official test set.')
    args = parser.parse_args()
    if not args.device.startswith('cuda:') or args.batch_size < 1 or not isfinite(args.budget_usd) or args.budget_usd <= 0:
        parser.error('Use an NVIDIA CUDA device and positive batch size and budget.')
    try:
        run(args)
    except KeyboardInterrupt:
        raise SystemExit('Interrupted. Completed local and GPT records are saved.') from None
    except (OSError, ValueError, RuntimeError, openslide.OpenSlideError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
