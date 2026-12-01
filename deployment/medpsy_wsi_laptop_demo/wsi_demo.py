#!/usr/bin/env python3
"""Run the training-free MedPsy, CONCH-Z and GPT pipeline on a local whole-slide image."""

import argparse
import base64
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
from getpass import GetPassWarning, getpass
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import re
from time import perf_counter
import warnings

import cv2
import numpy as np
import openslide
from PIL import Image

os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import torch


ROOT = Path(__file__).resolve().parent
QUESTION = 'Is metastatic carcinoma visible in this H&E-stained lymph-node slide?'
GPT_MODEL = 'gpt-5.4-mini-2026-03-17'
PATCH_SIZE, CANDIDATE_CAP, TOP_K, IMAGE_SIDE = 1024, 256, 8, 512
PLANNER_PROMPT = (
    'Generate exactly five short search phrases for retrieving H&E image patches relevant to the question. '
    'Describe concrete visual features a person could point to in one microscopic patch, such as '
    'cell shape, nuclear appearance, or how cells are arranged relative to surrounding tissue. '
    'Each line should describe a different plausible appearance. These are alternative search cues. '
    'Exclude definitions, disease names by themselves, clinical history, other stains, and conclusions. '
    'Use only a numbered list, with one short noun phrase per line. Stop after item 5.'
)
GPT_PROMPT = (
    'Given the image crops, answer the question with YES or NO. In one or two short sentences, '
    'explain what you saw and cite the crop IDs that most influenced your answer. '
    'Return only the requested JSON.'
)


def save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def get_key():
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if key:
        return key
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        try:
            key = getpass('OpenAI API key (hidden; not saved): ').strip()
        except (GetPassWarning, EOFError) as exc:
            raise ValueError('Open an interactive terminal to enter the key, or set OPENAI_API_KEY.') from exc
    if not key:
        raise ValueError('OpenAI API key is required for a live run.')
    return key


def select_backend(request, precision):
    cuda_available = torch.cuda.is_available()
    nvidia_cuda = cuda_available and torch.version.cuda is not None
    mps_available = torch.backends.mps.is_available()
    automatic = 'cuda:0' if cuda_available else 'mps' if mps_available else 'cpu'
    device = torch.device(automatic if request == 'auto' else request)
    if (device.type not in ('cpu', 'cuda', 'mps') or (device.type == 'cuda' and not cuda_available)
            or (device.type == 'mps' and not mps_available)):
        raise ValueError('Select an available CUDA, ROCm, or MPS device, or use --device cpu.')
    quantized = device.type == 'cuda' and nvidia_cuda and precision != 'fp32'
    if precision == 'quantized' and not quantized:
        raise ValueError('The experiment’s INT8 path requires an NVIDIA CUDA device.')
    if quantized:
        from cuda_int8_linear import check_cuda_int8

        try:
            if not nvidia_cuda or importlib.util.find_spec('bitsandbytes') is None:
                raise RuntimeError('CUDA-enabled bitsandbytes and native CUDA INT8 are required.')
            with torch.cuda.device(device):
                check_cuda_int8()
        except (RuntimeError, OSError) as exc:
            if request != 'auto' or precision == 'quantized':
                raise ValueError(f'CUDA INT8 check failed: {exc} Use --precision fp32 to select FP32.') from exc
            print(f'CUDA INT8 check failed. Using CPU FP32 ({exc}).', flush=True)
            return torch.device('cpu'), False
    return device, quantized


def parse_cues(raw, thinking):
    if thinking:
        _, marker, raw = raw.rpartition('</think>')
        if not marker:
            return []
    raw = raw.replace('<|im_end|>', '').strip()
    cues = {}
    for phrase in re.findall(r'^\s*(?:\d+[.):]|[-*])\s+(.+?)\s*$', raw, flags=re.M):
        phrase = phrase.strip(' *".\x60')
        if phrase and ':' not in phrase and len(phrase) <= 160:
            cues.setdefault(phrase.casefold(), phrase)
    return list(cues.values())[:5]


def generate_cues(path, question, device, quantized, *, check_cancel=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, fix_mistral_regex=False)
    options = {'local_files_only': True, 'dtype': torch.float32, 'attn_implementation': 'eager'}
    if quantized:
        from transformers import BitsAndBytesConfig

        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        options.update(dtype=dtype, quantization_config=BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_skip_modules=['lm_head']), device_map={'': str(device)})
    planner = AutoModelForCausalLM.from_pretrained(path, **options).eval()
    if not quantized:
        planner.to(device)
    load_seconds = perf_counter() - started
    started = perf_counter()
    prompt = f'{PLANNER_PROMPT}\n\nQuestion: {question}'
    best = []
    attempts = 0
    kwargs = {}
    if check_cancel is not None:
        from transformers import StoppingCriteria, StoppingCriteriaList

        class CancellationCheck(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                check_cancel()
                return False

        kwargs['stopping_criteria'] = StoppingCriteriaList([CancellationCheck()])
    try:
        if check_cancel is not None:
            check_cancel()
        modes = (True, False) if quantized else (False, True)
        for thinking in modes:
            attempts += 1
            inputs = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], enable_thinking=thinking,
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(device)
            with torch.inference_mode():
                output = planner.generate(
                    **inputs, do_sample=False, max_new_tokens=2048 if thinking else 192,
                    pad_token_id=tokenizer.pad_token_id, temperature=1.0, top_p=1.0, top_k=50,
                    disable_compile=True, **kwargs,
                )
            if check_cancel is not None:
                check_cancel()
            raw = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:].cpu(), skip_special_tokens=not thinking)
            cues = parse_cues(raw, thinking)
            if len(cues) > len(best):
                best = cues
            if len(best) == 5:
                break
    finally:
        del planner
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        elif device.type == 'mps':
            torch.mps.empty_cache()
    if not best:
        raise ValueError('MedPsy returned no usable visual search cues after two attempts.')
    return best, {'medpsy_load_seconds': load_seconds, 'cue_generation_seconds': perf_counter() - started,
                  'planner_attempts': attempts}


def load_conch(path, device, quantized):
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True).eval().float()
    if quantized:
        from cuda_int8_linear import convert_cuda_linears

        if not convert_cuda_linears(encoder.visual):
            raise ValueError('CONCH-Z has no converted visual linear layers.')
    encoder.to(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
    return encoder


def sample_candidates(slide, *, candidate_cap=CANDIDATE_CAP):
    width, height = slide.dimensions
    thumb = np.asarray(slide.get_thumbnail((2048, 2048)).convert('RGB'))
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    tissue = ((hsv[:, :, 1] > 35) & (hsv[:, :, 2] < 250)).astype(np.uint8)
    for operation, size in ((cv2.MORPH_OPEN, 3), (cv2.MORPH_CLOSE, 5)):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        tissue = cv2.morphologyEx(tissue, operation, kernel)
    th, tw = tissue.shape
    eligible = []
    for y in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):
        top = round(y * th / height)
        bottom = max(top + 1, round((y + PATCH_SIZE) * th / height))
        for x in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):
            left = round(x * tw / width)
            right = max(left + 1, round((x + PATCH_SIZE) * tw / width))
            fraction = float(tissue[top:bottom, left:right].mean())
            if fraction >= 0.5:
                eligible.append((x, y, fraction))
    if not eligible:
        raise ValueError('No complete 1024-pixel crops pass the tissue filter.')

    centers = np.asarray([((x + 512) / width, (y + 512) / height) for x, y, _ in eligible])
    fractions = np.asarray([fraction for _, _, fraction in eligible])
    used = np.zeros(len(eligible), dtype=bool)
    distances = np.full(len(eligible), np.inf)
    index = int(np.argmax(fractions))
    chosen = []
    for _ in range(min(candidate_cap, len(eligible))):
        chosen.append(eligible[index])
        used[index] = True
        distances = np.minimum(distances, ((centers - centers[index]) ** 2).sum(axis=1))
        distances[used] = -1
        index = int(np.argmax(distances + 1e-9 * fractions))
    return chosen, len(eligible)


def encode_patches(slide, candidates, encoder, device, batch_size, *, check_cancel=None, on_batch=None):
    batches = []
    for start in range(0, len(candidates), batch_size):
        if check_cancel is not None:
            check_cancel()
        images = [
            encoder.eval_transform(slide.read_region((x, y), 0, (PATCH_SIZE, PATCH_SIZE)).convert('RGB'))
            for x, y, _ in candidates[start:start + batch_size]
        ]
        with torch.inference_mode():
            batches.append(encoder.encode_image(torch.stack(images).to(device)).float().cpu().numpy())
        done = min(start + batch_size, len(candidates))
        if on_batch is not None:
            on_batch(done, len(candidates))
        if start == 0 or done == len(candidates) or done % max(64, batch_size) == 0:
            print(f'  Encoded {done}/{len(candidates)} patches.', flush=True)
    # Match the evaluated FP16 embedding-storage round trip in memory.
    return np.concatenate(batches).astype(np.float16).astype(np.float32)


def normalize(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('CONCH-Z produced invalid or zero-length embeddings.')
    return features / norms


def rank_patches(scores):
    order = np.argsort(-scores, axis=0, kind='stable')
    ranks = np.argsort(order, axis=0, kind='stable')
    best_cues = ranks.argmin(axis=1)
    patch_indices = np.arange(len(ranks))
    best_ranks = ranks[patch_indices, best_cues]
    best_scores = scores[patch_indices, best_cues]
    selected = {}
    for cue, index in enumerate(order[0]):
        selected.setdefault(int(index), cue)
    for index in np.lexsort((patch_indices, -best_scores, best_ranks)):
        if len(selected) >= TOP_K:
            break
        selected.setdefault(int(index), int(best_cues[index]))
    return list(selected.items())


def make_request(slide, question, model, candidates, cues, scores, selected):
    prompt = f'{GPT_PROMPT}\n\nQuestion: {question}'
    content = [{'type': 'input_text', 'text': prompt}]
    patches = []
    for number, (index, cue) in enumerate(selected, 1):
        patch_id = f'P{number}'
        x, y, tissue = candidates[index]
        rgb = np.asarray(slide.read_region((x, y), 0, (PATCH_SIZE, PATCH_SIZE)).convert('RGB'))
        crop = Image.fromarray(cv2.resize(rgb, (IMAGE_SIDE, IMAGE_SIDE), interpolation=cv2.INTER_AREA))
        with BytesIO() as buffer:
            crop.save(buffer, format='JPEG', quality=95)
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
        content.extend([
            {'type': 'input_text', 'text': patch_id},
            {'type': 'input_image', 'detail': 'high', 'image_url': f'data:image/jpeg;base64,{encoded}'},
        ])
        patches.append({'id': patch_id, 'level0_x': x, 'level0_y': y, 'level0_size': PATCH_SIZE,
                        'tissue_fraction': tissue, 'cue': cues[cue], 'cosine_similarity': float(scores[index, cue])})
    schema = {'type': 'object', 'properties': {
        'answer': {'type': 'string', 'enum': ['YES', 'NO']},
        'explanation': {'type': 'string'},
        'patch_ids': {'type': 'array', 'items': {'type': 'string', 'enum': [p['id'] for p in patches]}},
    }, 'required': ['answer', 'patch_ids', 'explanation'], 'additionalProperties': False}
    request = {'model': model, 'input': [{'role': 'user', 'content': content}], 'store': False,
               'reasoning': {'effort': 'none'}, 'max_output_tokens': 256,
               'text': {'format': {'type': 'json_schema', 'name': 'wsi_binary_answer_with_explanation',
                                   'strict': True, 'schema': schema}}}
    return request, patches


def validate_preview(request, patches):
    inputs = request['input'][0]['content']
    images = [item for item in inputs if item['type'] == 'input_image']
    labels = [item.get('text') for item in inputs[1::2]]
    if (len(images) != len(patches) or len(inputs) != 1 + len(patches) * 2
            or labels != [patch['id'] for patch in patches]):
        raise ValueError('Unaligned GPT image and crop IDs.')
    for image in images:
        with Image.open(BytesIO(base64.b64decode(image['image_url'].split(',', 1)[1], validate=True))) as decoded:
            decoded.load()
            if decoded.format != 'JPEG' or decoded.size != (IMAGE_SIDE, IMAGE_SIDE) or image['detail'] != 'high':
                raise ValueError('Invalid GPT image in offline preview.')


def read_answer(response, patches):
    if response.status != 'completed':
        raise ValueError(f'GPT returned status {response.status}.')
    result = json.loads(response.output_text)
    if not isinstance(result, dict) or set(result) != {'answer', 'explanation', 'patch_ids'}:
        raise ValueError('GPT output differs from the requested schema.')
    ids = result['patch_ids']
    if (result['answer'] not in ('YES', 'NO') or not isinstance(result['explanation'], str)
            or not result['explanation'].strip() or not isinstance(ids, list)
            or any(not isinstance(p, str) or p not in {row['id'] for row in patches} for p in ids)
            or len(ids) != len(set(ids)) or (result['answer'] == 'YES' and not ids)):
        raise ValueError('GPT returned an invalid answer, explanation or patch citation.')
    return result


def process_slide(path, question, cues, queries, encoder, device, client, args, *,
                  on_stage=None, on_request=None, check_cancel=None, before_gpt=None):
    progress = on_stage or (lambda *_: None)
    started = perf_counter()
    durations = {}
    with openslide.OpenSlide(str(path)) as slide:
        size = list(slide.dimensions)
        progress(3, 'Filtering tissue and sampling the slide…')
        candidates, eligible = sample_candidates(slide)
        durations['sampling_seconds'] = perf_counter() - started
        phase = perf_counter()
        progress(4, 'Encoding candidate crops with CONCH-Z…')
        on_batch = (lambda done, total: progress(4, f'Encoded {done} of {total} candidate crops…', done / total)
                    ) if on_stage is not None else None
        features = encode_patches(slide, candidates, encoder, device, args.batch_size,
                                  check_cancel=check_cancel, on_batch=on_batch)
        durations['image_encoding_seconds'] = perf_counter() - phase
        phase = perf_counter()
        progress(5, 'Selecting the top visual matches…')
        scores = normalize(features) @ queries.T
        selected = rank_patches(scores)
        durations['ranking_seconds'] = perf_counter() - phase
        phase = perf_counter()
        request, patches = make_request(slide, question, args.gpt_model, candidates, cues, scores, selected)
        durations['request_preparation_seconds'] = perf_counter() - phase
    result = {'file': str(path), 'file_bytes': path.stat().st_size, 'dimensions_level0': size,
              'eligible_crops': eligible, 'candidates': len(candidates), 'patches': patches, 'seconds': durations}
    if on_request is not None:
        on_request(request, patches)
    if client is None:
        progress(6, 'Checking the GPT request offline…')
        validate_preview(request, patches)
        result.update(status='OFFLINE_VERIFIED', gpt_calls=0)
        durations['gpt_seconds'] = None
    else:
        from openai import OpenAIError

        progress(6, 'Asking GPT to review the selected crops…')
        if before_gpt is not None:
            before_gpt()

        phase = perf_counter()
        result['gpt_calls'] = 1
        try:
            response = client.responses.create(**request)
            result['response_id'] = response.id
            result['usage'] = response.usage.model_dump() if response.usage is not None else None
            result.update(read_answer(response, patches), status='OK')
        except OpenAIError as exc:
            result.update(status='API_ERROR', error=type(exc).__name__)
        except (ValueError, TypeError) as exc:
            result.update(status='INVALID_RESPONSE', error=str(exc))
        durations['gpt_seconds'] = perf_counter() - phase
    durations['total_slide_seconds'] = perf_counter() - started
    return result


def choose_inputs(args):
    if args.mode == 'manual':
        image = args.image or Path(input('Whole-slide image path: ').strip().strip('"\x27'))
        question = args.question if args.question is not None else input('Yes/no question: ')
        paths = [image.expanduser().resolve()]
    else:
        if args.image is not None:
            raise ValueError('--image is available in manual mode.')
        manifest = json.loads((ROOT/'slides/manifest.json').read_text(encoding='utf-8'))
        slides = manifest['slides'] if args.mode == 'all' else [manifest['slides'][0]]
        paths = [ROOT/'slides'/row['file'] for row in slides]
        question = args.question if args.question is not None else QUESTION
    if not question.strip():
        raise ValueError('Enter a nonempty yes/no question.')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Slide not found: {path}')
    return paths, question.strip()


def run(args):
    paths, question = choose_inputs(args)
    for path in (args.medpsy_model, args.conch_model):
        if not all((path/name).is_file() for name in ('config.json', 'model.safetensors')):
            raise ValueError(f'Model files are missing under {path}. Run prepare_models.py or supply a local directory.')
    client = nullcontext()
    if not args.dry_run:
        from openai import OpenAI

        client = OpenAI(api_key=get_key(), max_retries=0, timeout=120)

    started = perf_counter()
    device, quantized = select_backend(args.device, args.precision)
    torch.set_num_threads(args.cpu_threads)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Using {device}. Precision: {"MedPsy INT8 + CONCH-Z visual W8A8" if quantized else "FP32"}.', flush=True)
    print(f'Question: {question}\nGenerating fresh MedPsy search cues...', flush=True)
    cues, shared = generate_cues(args.medpsy_model, question, device, quantized)
    for i, cue in enumerate(cues, 1):
        print(f'  {i}. {cue}', flush=True)
    print('Loading CONCH-Z...', flush=True)
    phase = perf_counter()
    encoder = load_conch(args.conch_model, device, quantized)
    shared['conch_load_seconds'] = perf_counter() - phase
    phase = perf_counter()
    with torch.inference_mode():
        tokens = encoder.tokenizer(['H&E histology showing ' + cue for cue in cues]).to(device)
        queries = normalize(encoder.encode_text(tokens).float().cpu().numpy())
    shared['cue_encoding_seconds'] = perf_counter() - phase
    shared['total_shared_setup_seconds'] = perf_counter() - started

    results = {'mode': args.mode, 'offline': args.dry_run, 'question': question, 'cues': cues,
               'device': str(device), 'quantized': quantized, 'batch_size': args.batch_size,
               'gpt_model': args.gpt_model, 'shared_setup': shared, 'slides': [],
               'expected_slides': len(paths)}
    with client as api:
        for i, path in enumerate(paths, 1):
            print(f'[{i}/{len(paths)}] {path.name}', flush=True)
            case_start = perf_counter()
            try:
                case = process_slide(path, question, cues, queries, encoder, device, api, args)
            except (OSError, ValueError, openslide.OpenSlideError) as exc:
                case = {'file': str(path), 'status': 'LOCAL_ERROR', 'error': str(exc), 'gpt_calls': 0,
                        'seconds': {'total_slide_seconds': perf_counter() - case_start}}
            results['slides'].append(case)
            results['total_run_seconds'] = perf_counter() - started
            if device.type == 'cuda':
                results['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
            save_json(args.output, results)
            print(f'  {case["status"]}: {case["seconds"]["total_slide_seconds"]:.2f}s.', flush=True)
            if case['status'] == 'OK':
                print(f'  {case["answer"]} | {case["explanation"]} | patches {", ".join(case["patch_ids"])}', flush=True)
            if case['status'] == 'API_ERROR':
                break
    print(f'Total elapsed {results["total_run_seconds"]:.2f}s. Saved {args.output}.', flush=True)
    return all(r['status'] in {'OK', 'OFFLINE_VERIFIED'} for r in results['slides'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('auto', 'manual', 'all'), nargs='?', default='auto')
    parser.add_argument('--image', type=Path, help='Path to a WSI for manual mode.')
    parser.add_argument('--question', help='Yes/no question to evaluate.')
    parser.add_argument('--medpsy-model', type=Path, default=ROOT/'models/medpsy-1.7b')
    parser.add_argument('--conch-model', type=Path, default=ROOT/'models/conch-z')
    parser.add_argument('--device', default='auto', help='auto, cpu, mps, or a CUDA/ROCm device such as cuda:0.')
    parser.add_argument('--precision', choices=('auto', 'quantized', 'fp32'), default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument('--gpt-model', default=GPT_MODEL)
    parser.add_argument('--dry-run', action='store_true', help='Run all local stages and verify the GPT request offline.')
    parser.add_argument('--output', type=Path, help='Save the JSON timing and answers to this file.')
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error('Batch size and CPU threads must be positive.')
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        args.output = ROOT/'results'/f'{args.mode}_{stamp}.json'
    args.medpsy_model = args.medpsy_model.expanduser().resolve()
    args.conch_model = args.conch_model.expanduser().resolve()
    try:
        ok = run(args)
    except KeyboardInterrupt:
        raise SystemExit('Interrupted. Completed slide records are saved at the output path.') from None
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
