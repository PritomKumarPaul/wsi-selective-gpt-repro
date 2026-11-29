"""Thumbnail-conditioned MedGemma cues and cue-ordered distinct crop selection."""

import re

import numpy as np

from gpt_requests import PATCH_IDS, atomic_json

QUESTION = 'Is metastatic carcinoma visible in this H&E-stained lymph-node slide?'
MAX_CUES = len(PATCH_IDS)

PLANNER_PROMPT = (
    'Use the low-magnification H&E thumbnail for tissue orientation. Write eight distinct visual cues '
    'that would help locate high-magnification patches relevant to answering the question. Each cue will '
    'be encoded as text and matched to patch images by a pathology image-text similarity model, then used '
    'to retrieve a crop for a second reviewer. Use short noun phrases that describe recognizable '
    'features or standard histology terms tied to visible morphology. Vary the cues across cell shape, '
    'nuclear features, cell arrangements, and relationships to surrounding tissue. The thumbnail is too '
    'coarse to confirm microscopic findings. Describe what to look for, even when it is not resolved in '
    'the thumbnail. Leave the slide diagnosis to the reviewer. Use at most twelve words per cue. '
    'Return exactly eight numbered lines, from 1. to 8., with no other text.\n\nQuestion: ' + QUESTION
)


PLANNER_RETRY = '\nUse the exact format 1. visual phrase through 8. visual phrase.'


PLANNER_FALLBACK = (
    'The input is a low-magnification H&E slide thumbnail. Use it for tissue orientation. '
    'Generate eight distinct visual search phrases for inspecting fine H&E patches to answer the question. '
    'Each phrase is a possible visual finding to search for, even if you cannot see it in the thumbnail. '
    'These phrases will be matched against H&E patches by an image-text similarity model. '
    'Include varied microscopic appearances across cells and tissue architecture. Use concrete, short noun '
    'phrases with at most twelve words each. Output exactly eight numbered lines, from 1. to 8. '
    'Give only the search phrases.\n\nQuestion: ' + QUESTION
)


class MedGemmaPlanner:
    def __init__(self, path, device, torch):
        from bitsandbytes.nn import Linear4bit
        from transformers import AutoProcessor, BitsAndBytesConfig, Gemma3ForConditionalGeneration

        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = 'left'
        self.dtype = torch.bfloat16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                   bnb_4bit_compute_dtype=self.dtype,
                                   llm_int8_skip_modules=['vision_tower', 'multi_modal_projector', 'lm_head'])
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=self.dtype, device_map={'': str(device)},
            quantization_config=quant, attn_implementation='sdpa',
        ).eval()
        self.layers = sum(isinstance(module, Linear4bit) for module in self.model.modules())
        if not self.layers:
            raise RuntimeError('MedGemma loaded without NF4 linear layers.')
        print(f'MedGemma loaded with {self.layers} NF4 language layers.', flush=True)

    def joint_mask(self, input_ids, images):
        torch = self.torch
        visual = input_ids == self.model.config.image_token_id
        start = visual & ~torch.nn.functional.pad(visual[:, :-1], (1, 0), value=False)
        if (start.sum().item() != images
                or visual.sum().item() != images * self.model.config.mm_tokens_per_image):
            raise ValueError('The joint prompt is missing one or more distinct image blocks.')
        groups = start.long().cumsum(dim=1)
        within_image = visual[:, :, None] & visual[:, None, :] & (groups[:, :, None] == groups[:, None, :])
        position = torch.arange(input_ids.shape[1], device=self.device)
        distance = position[:, None] - position[None, :]
        causal = distance >= 0
        window = self.model.config.get_text_config().sliding_window
        allowed = {'full_attention': causal | within_image,
                   'sliding_attention': (causal & (distance < window)) | within_image}
        return {kind: torch.zeros_like(mask, dtype=self.dtype).masked_fill(
                    ~mask, torch.finfo(self.dtype).min)[:, None] for kind, mask in allowed.items()}

    def prefill_joint(self, conversation, images, max_new_tokens):
        inputs = self.processor.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt',
        ).to(self.device)
        ids = inputs['input_ids']
        limit = self.model.config.get_text_config().max_position_embeddings
        if ids.shape[1] + max_new_tokens > limit:
            raise ValueError(f'Joint prompt exceeds the {limit}-token model context.')
        output = self.model(input_ids=ids, pixel_values=inputs['pixel_values'].to(self.dtype),
                            attention_mask=self.joint_mask(ids, images), use_cache=True, logits_to_keep=1)
        return output, ids.shape[1]

    def generate_text(self, conversation, image_count, budget):
        torch = self.torch
        eos = self.model.generation_config.eos_token_id
        end = {eos} if isinstance(eos, int) else set(eos or ())
        turn = self.tokenizer.encode('<end_of_turn>', add_special_tokens=False)
        if len(turn) == 1:
            end.add(turn[0])
        generated = []
        finished = False
        with torch.inference_mode():
            output, _ = self.prefill_joint(conversation, image_count, budget)
            for step in range(budget):
                token = output.logits[:, -1].argmax(dim=-1)
                value = int(token.item())
                if value in end:
                    finished = True
                    break
                generated.append(value)
                if step + 1 < budget:
                    output = self.model(input_ids=token[:, None], past_key_values=output.past_key_values,
                                        use_cache=True, logits_to_keep=1)
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, finished


class NoUsableCues(ValueError):
    pass


def parse_hints(raw, ended):
    if re.match(r'^\s*(?:<unused94>)?thought\b', raw, re.I):
        _, marker, raw = raw.partition('<unused95>')
        if not marker:
            return []
    cleaned = re.sub(r'<(?:start_of_turn|end_of_turn|bos|eos|pad)>', '', raw)
    lines = cleaned.replace('**', '').splitlines()
    if not ended:
        lines = lines[:-1]
    # MedGemma can emit FIND-prefixed lines or continue its list beyond eight.
    item = re.compile(r'^\s*(?:\d+[.)]|FIND|[-*])\s+(.+?)\s*$', re.I)
    lead_in = r'^(?:(?:look for|identify|observe|note|assess|check for|examine)\s+)?(?:the presence of\s+)?'
    hints = {}
    for line in lines:
        match = item.fullmatch(line)
        if match:
            phrase = re.sub(lead_in, '', match[1], flags=re.I).strip(' \t*"\x60.')
            if phrase and ':' not in phrase and len(phrase.split()) <= 12:
                hints.setdefault(phrase.casefold(), phrase)
    return list(hints.values())[:MAX_CUES]


def plan_hints(model, thumbnail, raw_path):
    attempts = []
    best = []
    for prompt in (PLANNER_PROMPT, PLANNER_PROMPT + PLANNER_RETRY, PLANNER_FALLBACK):
        content = [{'type': 'image', 'image': thumbnail}, {'type': 'text', 'text': prompt}]
        raw, ended = model.generate_text([{'role': 'user', 'content': content}], 1, 240)
        hints = parse_hints(raw, ended)
        attempts.append({'raw': raw, 'ended': ended, 'usable_hints': hints})
        atomic_json(raw_path, attempts)
        if len(hints) == MAX_CUES:
            return hints
        if len(hints) > len(best):
            best = hints
    if best:
        print(f'  Using {len(best)} valid cues after the planner retries.', flush=True)
        return best
    raise NoUsableCues(f'MedGemma returned no usable search cues. See {raw_path}.')


def choose_patches(scores):
    """In cue order, reserve the highest-similarity still-unused crop for each cue."""
    chosen, used = [], set()
    for cue, order in enumerate(np.argsort(-scores, axis=0, kind='stable').T):
        for rank, index in enumerate(order, start=1):
            index = int(index)
            if index not in used:
                chosen.append((index, cue, rank))
                used.add(index)
                break
    return chosen
