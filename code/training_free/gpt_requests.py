"""Shared patches-only GPT protocol for the CAMELYON16 training-free benchmarks."""

import base64
from collections import Counter
from copy import deepcopy
import fcntl
from getpass import GetPassWarning, getpass
import hashlib
import io
import json
from statistics import mean
from time import perf_counter
import warnings

import cv2
import numpy as np
import openslide
from PIL import Image

PATCH_SIZE = 1024


MODEL = 'gpt-5.4-mini-2026-03-17'


IMAGE_SIDE = 512


REQUEST_ALLOWANCE_USD = 0.02


SKIPPED_GPT_STATUSES = frozenset({'PREPARE_FAILED', 'INVALID_RESPONSE'})


INPUT_RATE, CACHED_INPUT_RATE, OUTPUT_RATE = 0.75, 0.075, 4.50


PATCH_IDS = [f'P{i}' for i in range(1, 9)]


EXPLANATION_FORMAT = {'type': 'json_schema', 'name': 'wsi_binary_answer_with_explanation', 'strict': True, 'schema': {
    'type': 'object', 'properties': {
        'answer': {'type': 'string', 'enum': ['YES', 'NO']},
        'patch_ids': {'type': 'array', 'items': {'type': 'string', 'enum': PATCH_IDS}},
        'explanation': {'type': 'string'},
    }, 'required': ['answer', 'patch_ids', 'explanation'], 'additionalProperties': False,
}}


def atomic_json(path, payload):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def image_input(image, detail):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=95)
    jpeg = buffer.getvalue()
    return ({'type': 'input_image', 'detail': detail,
             'image_url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii')},
            hashlib.sha256(jpeg).hexdigest())


def render_patch(slide, x, y, side, output_side):
    rgb = np.asarray(slide.read_region((x, y), 0, (side, side)).convert('RGB'))
    return Image.fromarray(cv2.resize(rgb, (output_side, output_side), interpolation=cv2.INTER_AREA))


def request_arguments(content, config):
    return {'model': config['model'], 'input': [{'role': 'user', 'content': content}],
            'store': config['store'], 'reasoning': {'effort': config['reasoning_effort']},
            'max_output_tokens': config['max_output_tokens'], 'text': {'format': config['format']}}


def citation_ids(response_format):
    return response_format['schema']['properties']['patch_ids']['items']['enum']


def config_for_case(config, case):
    supplied = case.get('citation_ids')
    if supplied is None or supplied == citation_ids(config['format']):
        return config
    format_ = deepcopy(config['format'])
    format_['schema']['properties']['patch_ids']['items']['enum'] = supplied
    return config | {'format': format_}


def parse_response(response, response_format):
    if response.status != 'completed':
        raise ValueError(f'API response status: {response.status}.')
    parsed = json.loads(response.output_text)
    schema = response_format['schema']
    if not isinstance(parsed, dict) or set(parsed) != set(schema['required']):
        raise ValueError('Response fields do not match the requested JSON schema.')
    properties = schema['properties']
    explanation = parsed['explanation' if 'explanation' in properties else 'observation']
    ids = parsed['patch_ids']
    if (parsed['answer'] not in properties['answer']['enum'] or not isinstance(ids, list)
            or any(i not in citation_ids(response_format) for i in ids) or len(set(ids)) != len(ids)
            or (parsed['answer'] == 'YES' and not ids)
            or not isinstance(explanation, str) or not explanation.strip()):
        raise ValueError('Invalid answer, patch citations, or explanation.')
    return parsed


def usage_summary(usage):
    if usage is None:
        return None, None
    cached = getattr(usage.input_tokens_details, 'cached_tokens', 0) or 0
    cost = ((usage.input_tokens - cached)*INPUT_RATE + cached*CACHED_INPUT_RATE
            + usage.output_tokens*OUTPUT_RATE) / 1_000_000
    return usage.model_dump(), cost


def report(records, planned_slides):
    valid = [r for r in records.values() if r['status'] == 'OK']
    positives = [r for r in valid if r['truth'] == 'tumor']
    normals = [r for r in valid if r['truth'] == 'normal']
    summary = {'planned_slides': planned_slides, 'valid_responses': len(valid),
               'correct': sum(r['correct'] for r in valid),
               'accuracy_including_abstentions': sum(r['correct'] for r in valid)/len(valid) if valid else None,
               'positive_slides_correct': sum(r['correct'] for r in positives), 'positive_slides_scored': len(positives),
               'normal_slides_correct': sum(r['correct'] for r in normals), 'normal_slides_scored': len(normals),
               'false_positives': sum(r['answer'] == 'YES' for r in normals),
               'false_negatives': sum(r['answer'] == 'NO' for r in positives),
               'insufficient_evidence': sum(r['answer'] == 'INSUFFICIENT_EVIDENCE' for r in valid),
               'positive_yes_with_cited_mask_hit': sum(r['answer'] == 'YES' and r['cited_mask_hit'] for r in positives),
               'positive_yes_total': sum(r['answer'] == 'YES' for r in positives),
               'estimated_cost_usd': sum(r.get('estimated_cost_usd') or 0 for r in records.values()),
               'api_seconds': sum(r.get('api_seconds', 0) for r in records.values()),
               'unresolved_slides': {s: r['status'] for s, r in records.items() if r['status'] != 'OK'}}
    return summary


def dry_run(config, output, *, prepare_content, selected):
    examples = []
    for case in selected:
        content, images = prepare_content(case, config['question'], config['prompt'])
        case_config = config_for_case(config, case)
        blocks = [i for i in request_arguments(content, case_config)['input'][0]['content']
                  if i['type'] == 'input_image']
        expected_details = ['high'] * len(case['patches'])
        if [b['detail'] for b in blocks] != expected_details:
            raise ValueError('Dry-run image count or detail levels differ from the expected request.')
        for block, info in zip(blocks, images, strict=True):
            jpeg = base64.b64decode(block['image_url'].split(',', 1)[1], validate=True)
            with Image.open(io.BytesIO(jpeg)) as img:
                img.load()
                if list(img.size) != info['size'] or img.format != 'JPEG':
                    raise ValueError('Dry-run image mismatch.')
        example = {'slide': case['stem'], 'images': images,
                   'text_blocks': [i['text'] for i in content if i['type'] == 'input_text']}
        if case_config is not config:
            example['format'] = case_config['format']
        examples.append(example)
        print(f'{case["stem"]}: verified {len(blocks)} JPEG images.', flush=True)
    atomic_json(output / 'dry_run.json', {'api_calls': 0, 'format': config['format'], 'examples': examples})


def prompt_api_key():
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        try:
            key = getpass('OpenAI API key (hidden; not saved): ').strip()
        except (GetPassWarning, EOFError) as exc:
            raise ValueError('Open an interactive terminal for hidden API key input.') from exc
    if not key:
        raise ValueError('API key cannot be empty.')
    return key


def camelyon_answer_details(case, parsed):
    mask_hits = {p for p, row in zip(PATCH_IDS, case['patches']) if float(row['tumor_mask_fraction']) > 0}
    expected = 'YES' if case['truth'] == 'tumor' else 'NO'
    return {'correct': parsed['answer'] == expected, 'cited_mask_hit': bool(set(parsed['patch_ids']) & mask_hits)}


def run_gpt(args, slides, config, api_key=None, *,
            prepare_content, save_report,
            continue_on_case_error=False):
    from openai import OpenAI

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.output / 'run.json'
        if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Output directory contains a different request configuration.')
        atomic_json(config_path, config)
        folder = args.output / 'responses'
        folder.mkdir(exist_ok=True)
        records = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*.json')}
        state = save_report(args.output, records, len(slides))
        allowed = {'OK'} | SKIPPED_GPT_STATUSES if continue_on_case_error else {'OK'}
        if any(row['status'] not in allowed for row in records.values()):
            raise ValueError(f'Unresolved requests in {folder}. Inspect them before resuming.')
        pending = [s for s in slides if s['stem'] not in records]
        if not pending:
            print(json.dumps(state, indent=2))
            return
        if state['estimated_cost_usd'] + REQUEST_ALLOWANCE_USD > args.budget_usd:
            raise ValueError('The budget is too small for another request.')
        key = api_key if api_key is not None else prompt_api_key()
        with OpenAI(api_key=key, max_retries=0, timeout=120) as client:
            del key
            for case in pending:
                if state['estimated_cost_usd'] + REQUEST_ALLOWANCE_USD > args.budget_usd:
                    print('Budget limit reached before the next request.', flush=True)
                    break
                started = perf_counter()
                path = folder / f'{case["stem"]}.json'
                try:
                    content, images = prepare_content(case, config['question'], config['prompt'])
                except (OSError, ValueError, openslide.OpenSlideError) as exc:
                    if not continue_on_case_error:
                        raise
                    record = {'status': 'PREPARE_FAILED', 'slide': case['stem'], 'truth': case['truth'],
                              'error': str(exc)}
                    atomic_json(path, record)
                    records[case['stem']] = record
                    state = save_report(args.output, records, len(slides))
                    print(f'{case["stem"]}: skipped GPT because crop preparation failed. See {path}.', flush=True)
                    continue
                record = {'status': 'IN_FLIGHT', 'slide': case['stem'], 'truth': case['truth'],
                          'images': images, 'image_prep_seconds': perf_counter() - started}
                atomic_json(path, record)
                started = perf_counter()
                case_config = config_for_case(config, case)
                try:
                    response = client.responses.create(**request_arguments(content, case_config))
                    record['api_seconds'] = perf_counter() - started
                    record['response_id'] = response.id
                    record['raw_output'] = response.output_text
                    record['usage'], record['estimated_cost_usd'] = usage_summary(response.usage)
                    if record['usage'] is None:
                        raise ValueError('API usage missing. Cannot track the budget safely.')
                    try:
                        parsed = parse_response(response, case_config['format'])
                        supplied = case.get('citation_ids', citation_ids(config['format'])[:len(case['patches'])])
                        if any(p not in supplied for p in parsed['patch_ids']):
                            raise ValueError('GPT cited a patch that was not sent.')
                    except (TypeError, ValueError) as exc:
                        if not continue_on_case_error:
                            raise
                        record.update(status='INVALID_RESPONSE', error=str(exc))
                        atomic_json(path, record)
                        records[case['stem']] = record
                        state = save_report(args.output, records, len(slides))
                        print(f'{case["stem"]}: recorded invalid GPT reply and its usage. See {path}.', flush=True)
                        continue
                    # Reference truth and mask overlaps are used for scoring after the response.
                    record.update(parsed, status='OK', **camelyon_answer_details(case, parsed))
                except Exception as exc:
                    record.update(status='STOPPED', error_type=type(exc).__name__)
                    if isinstance(exc, ValueError):
                        record['error'] = str(exc)
                    atomic_json(path, record)
                    records[case['stem']] = record
                    save_report(args.output, records, len(slides))
                    raise ValueError(f'Stopped after {case["stem"]}. See {path}.') from None
                atomic_json(path, record)
                records[case['stem']] = record
                state = save_report(args.output, records, len(slides))
                print(f'{len(records)}/{len(slides)} {case["stem"]}: {record["answer"]}; '
                      f'${state["estimated_cost_usd"]:.5f} estimated cumulative cost', flush=True)
        print(json.dumps(state, indent=2))


GPT_PROMPT = (
    'These are high-magnification H&E image crops from one lymph-node slide. Each crop is labeled with '
    'the visual search cue used to retrieve it. Check what is visible in the crop itself before drawing '
    'a conclusion. These crops cover selected regions of the slide. '
    'Answer YES if metastatic carcinoma is visibly present in a crop; otherwise answer NO. '
    'Explain your answer in one or two short sentences using visible tissue features. Cite relevant '
    'patch IDs, and cite at least one patch for YES. Return only the requested JSON.'
)


CROP_IDS_GPT_PROMPT = (
    'Given the image crops, answer the question with YES or NO. In one or two short sentences, '
    'explain what you saw and cite the crop IDs that most influenced your answer. '
    'Return only the requested JSON.'
)


def prepare_content(case, question, prompt, *, include_cues=True):
    if not 1 <= len(case['patches']) <= len(PATCH_IDS):
        raise ValueError(f'{case["stem"]}: expected one to {len(PATCH_IDS)} patches for GPT.')
    content = [{'type': 'input_text', 'text': f'{prompt}\n\nQuestion: {question}'}]
    images = []
    with openslide.OpenSlide(case['image']) as slide:
        width, height = slide.dimensions
        for patch_id, patch in zip(PATCH_IDS[:len(case['patches'])], case['patches'], strict=True):
            x, y, side = (patch[key] for key in ('level0_x', 'level0_y', 'level0_patch_size'))
            if side != PATCH_SIZE or x < 0 or y < 0 or x + side > width or y + side > height:
                raise ValueError(f'{case["stem"]} {patch_id}: invalid crop box.')
            crop = render_patch(slide, x, y, side, IMAGE_SIDE)
            item, digest = image_input(crop, 'high')
            label = f'{patch_id} — Search cue: {patch["search_cue"]}.' if include_cues else patch_id
            content.extend([{'type': 'input_text', 'text': label}, item])
            images.append({'id': patch_id, 'size': list(crop.size), 'sha256': digest})
    return content, images


def patch_reference_metrics(responses, local):
    """Score each cited crop against the predicted label and saved tumor-mask overlap."""
    labels = ('YES', 'NO')
    correct, total = Counter(), Counter()
    for name, row in responses.items():
        answer = row['answer']
        if answer not in labels:
            continue
        patches = local[name]['patches']
        mask_hits = {patch_id: float(patch['tumor_mask_fraction']) > 0
                     for patch_id, patch in zip(PATCH_IDS[:len(patches)], patches, strict=True)}
        total[answer] += len(row['patch_ids'])
        correct[answer] += sum(mask_hits[patch_id] == (answer == 'YES') for patch_id in row['patch_ids'])

    def counts(hits, refs):
        return {'correct_patch_ref': hits, 'all_patch_ref': refs, 'accuracy': hits / refs if refs else None}

    return counts(sum(correct.values()), sum(total.values())) | {
        'by_answer': {answer: counts(correct[answer], total[answer]) for answer in labels},
    }


def report_gpt(output, responses, planned, local, local_skips):
    summary = report(responses, planned)
    valid = {key: row for key, row in responses.items() if row['status'] == 'OK'}
    counts = Counter((row['truth'], row['answer']) for row in valid.values())
    tn, fp = counts['normal', 'NO'], counts['normal', 'YES']
    fn, tp = counts['tumor', 'NO'], counts['tumor', 'YES']
    summary.update({
        'accuracy': (tp + tn) / len(valid) if valid else None,
        'classification_coverage': len(valid) / planned,
        'patch_reference_accuracy': patch_reference_metrics(valid, local),
        'skipped_local': local_skips,
        'skipped_gpt': {name: {'status': row['status'], 'reason': row['error']} for name, row in responses.items()
                        if row['status'] in SKIPPED_GPT_STATUSES},
        'unresolved_slides': {name: row['status'] for name, row in responses.items()
                              if row['status'] not in {'OK'} | SKIPPED_GPT_STATUSES},
        'pending_slides': planned - len(local_skips) - len(responses),
        'confusion_matrix_labels': ['NO', 'YES'], 'confusion_matrix': [[tn, fp], [fn, tp]],
        'f1_tumor': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        'precision_tumor': tp / (tp + fp) if tp + fp else None,
        'sensitivity': tp / (tp + fn) if tp + fn else None,
        'specificity': tn / (tn + fp) if tn + fp else None,
        'mean_api_seconds': mean(row['api_seconds'] for row in valid.values()) if valid else None,
        'per_slide': [
            {'slide': name, 'truth': row['truth'], 'answer': row['answer'], 'correct': row['correct'],
             'explanation': row['explanation'], 'cited_patches': row['patch_ids'],
             'top8_hits': local[name]['top_hits'],
             'patches_sent': len(local[name]['patches']),
             'cache_hit': local[name]['cache_hit'],
             'local_seconds': local[name]['local_seconds'], 'image_prep_seconds': row['image_prep_seconds'],
             'api_seconds': row['api_seconds'], 'estimated_cost_usd': row['estimated_cost_usd'],
             'pipeline_seconds': local[name]['local_seconds'] + row['image_prep_seconds'] + row['api_seconds']}
            for name, row in valid.items()],
    })
    summary.update({
        'completed_predictions': len(valid),
        'gpt_responses_with_usage': sum(row.get('usage') is not None for row in responses.values()),
    })
    atomic_json(output / 'summary.json', summary)
    return summary
