#!/usr/bin/env python3
"""Download pinned local checkpoints for the demo and training-free benchmarks."""

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = {
    'medpsy': ('qvac/MedPsy-1.7B', 'a5c305c5d100f469febe0c8f74a229b7edd0f259', 'medpsy-1.7b'),
    'conch': ('MahmoodLab/CONCH-Z', '60211fced9c25a014494e248eedb6a6be80109f7', 'conch-z'),
    'medgemma': ('google/medgemma-1.5-4b-it', '91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b', 'medgemma-1.5-4b-it'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('both', 'all', *MODELS), default='both')
    parser.add_argument('--models-dir', type=Path, default=ROOT/'models')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Download workers must be positive.')
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    selected = {'both': ('medpsy', 'conch'), 'all': tuple(MODELS)}.get(args.model, (args.model,))
    try:
        for key in selected:
            repo, revision, folder = MODELS[key]
            destination = args.models_dir.expanduser().resolve()/folder
            print(f'{repo} at {revision} → {destination}', flush=True)
            snapshot_download(
                repo_id=repo, revision=revision, local_dir=str(destination), max_workers=args.workers,
                allow_patterns=['*.safetensors', '*.json', '*.py', '*.txt', '*.jinja', '*.model',
                                'README.md', 'LICENSE', 'ATTRIBUTIONS.md'],
            )
            required = ['config.json', 'tokenizer.json']
            if key == 'medgemma':
                index = 'model.safetensors.index.json'
                shards = json.loads((destination / index).read_text(encoding='utf-8'))['weight_map']
                required.extend([index, 'preprocessor_config.json', *sorted(set(shards.values()))])
            else:
                required.append('model.safetensors')
            if not all((destination / name).is_file() for name in required):
                raise ValueError(f'Incomplete checkpoint at {destination}.')
            print(f'Ready: {destination}', flush=True)
    except GatedRepoError:
        raise SystemExit('Accept access to the gated model on Hugging Face, run hf auth login, and retry.') from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    except KeyboardInterrupt:
        raise SystemExit('Download interrupted. Rerun the same command to reuse the Hugging Face download state.') from None


if __name__ == '__main__':
    main()
