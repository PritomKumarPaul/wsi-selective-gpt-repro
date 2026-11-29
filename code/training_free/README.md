# Training-free CAMELYON16 benchmarks

These commands run the two final training-free protocols from raw slides and public model checkpoints. They share the same mask-blind sampler and W8A8 CONCH-Z features, and each makes one GPT call per slide with a usable crop packet in live mode.

| Step | MedGemma | MedPsy |
|---|---|---|
| Cue planner | NF4 MedGemma 1.5 4B with BF16 vision, given the question and a 512-pixel whole-slide thumbnail for each slide | INT8 MedPsy 1.7B, given the question once as text for the cohort |
| Cue handling | Requests eight distinct cues. Tries up to three prompts and uses the longest valid list if fewer than eight are recovered. Skips the slide if no cue is usable. | Generates five distinct cues once and reuses them for all slides. |
| Selection | In cue order, selects the highest cosine match among unused crops. | Reserves each cue's first-ranked crop once, then fills to eight unused crops by best rank across cues. Ties use the associated cosine, then candidate order. |
| GPT input | Up to eight high-detail 512 × 512 crops, each with its selecting cue. | Up to eight high-detail 512 × 512 crops, each with its selecting cue. |

Both methods use one 1024 × 1024 level-0 grid with stride 1024, filter at 50% thumbnail tissue after HSV and morphology, and spatially sample up to 256 eligible crops. The sampler starts at the highest tissue fraction, then chooses crops with the farthest normalized center from the existing selection. CONCH-Z applies its published evaluation transform and encodes the crops and short text cues. Masks only score overlap after selection. GPT gets the same question, prompt, and response schema in both methods, with cue-labeled crops and a maximum of 256 output tokens. It returns YES/NO, a short explanation, and cited patch IDs. No threshold gate is applied. Thumbnail images, coordinates and mask labels stay local.

## Setup

Run these benchmark commands from the **root of this repository** in Linux on an NVIDIA CUDA GPU. Follow the root environment setup and install the planner's quantization dependency.

~~~bash
python -m pip install bitsandbytes==0.48.2
~~~

Request access to [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z) and [MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it) before the respective model downloads.

~~~bash
hf auth login
~~~

~~~bash
python deployment/medpsy_wsi_laptop_demo/prepare_models.py --model all
~~~

The default path is the demo's ignored `models/` directory. For only the MedPsy method, omit `--model all` to download MedPsy and CONCH-Z. If you already have the checkpoints, use the benchmark's `--planner-model` and `--conch-model` flags to select them.

## Offline smoke test

Download two official test slides, the positive slide's mask, and the evaluation CSV. The checksum-verified subset is 2.79 GiB. You can use an existing CAMELYON16 directory instead.

~~~bash
python deployment/medpsy_wsi_laptop_demo/download_slides.py --scope smoke --dest "$HOME/data/camelyon16-test"
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medpsy --data "$HOME/data/camelyon16-test" --output runs/medpsy-smoke --cache cache/camelyon16-w8a8 --smoke-test
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medgemma --data "$HOME/data/camelyon16-test" --output runs/medgemma-smoke --cache cache/camelyon16-w8a8 --smoke-test
~~~

Both smoke commands use the normal candidate cap and validate the serialized GPT payload locally. Check the resulting `dry_run.json` for the exact text blocks, image count, and image digests.

## Reproduce the official test runs

The test-only download includes 129 images, 129 masks, the cohort reference CSV, and the dataset license. It totals 208.42 GiB. Use `--plan` first to review the requested files. The same destination can be expanded from the two smoke slides. To run the supervised MLP workflow as well, use the full training-and-test downloader described in the root README.

~~~bash
python deployment/medpsy_wsi_laptop_demo/download_slides.py --scope test --dest "$HOME/data/camelyon16-test"
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medpsy --data "$HOME/data/camelyon16-test" --output runs/medpsy-test --cache cache/camelyon16-w8a8 --gpt
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medgemma --data "$HOME/data/camelyon16-test" --output runs/medgemma-test --cache cache/camelyon16-w8a8 --gpt
~~~

To evaluate only the retriever, run the same command with `--retrieval-only` in place of `--gpt`. The second method can reuse the image features the first method builds. The cache checks the input file, model identity, sampler, GPU, and batch size. Use a different cache directory when those settings change. The laptop deployment instead builds embeddings in memory for every invocation.

Live mode uses `gpt-5.4-mini-2026-03-17`, with up to 129 billable calls per method. It uses a hidden terminal key prompt or an already-set `OPENAI_API_KEY`. `--budget-usd` defaults to a $0.60 local usage-based estimate cap with a $0.02 reserve before each request. Actual charges are determined by the API. If a request was interrupted with unknown status, the runner stops before sending further requests from that output directory until the response record is reconciled.

Each run writes per-slide local records, `retrieval_per_slide.csv`, and `retrieval_summary.json`. Live mode adds `gpt/responses/` and `gpt/summary.json` with classification coverage, accuracy, F1, sensitivity, specificity, the confusion matrix, explanations, and estimated cost. Rerun with the same options and output path to continue from completed stages. The code rebuilds the evaluated protocol from scratch. Fresh model generations and GPT replies can differ from the historical run.
