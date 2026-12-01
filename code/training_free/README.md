# MedPsy CAMELYON16 benchmark

The final training-free configuration uses INT8 MedPsy to generate five visual search cues from the question, W8A8 CONCH-Z to rank image crops, and GPT to classify the slide. GPT receives the question, up to eight 512 × 512 crops labeled by ID, and a generic instruction to return YES or NO, a short visual explanation, and the most influential crop IDs. Live evaluation makes one GPT call per usable slide.

## Setup

Run these commands from the repository root on Linux with an NVIDIA CUDA GPU. Follow the [root environment setup](../../README.md#1-set-up-the-environment), install bitsandbytes, and request [CONCH-Z access](https://huggingface.co/MahmoodLab/CONCH-Z).

~~~bash
python -m pip install bitsandbytes==0.48.2
~~~

~~~bash
hf auth login
~~~

~~~bash
python deployment/medpsy_wsi_laptop_demo/prepare_models.py
~~~

The default download prepares MedPsy and CONCH-Z in the demo's ignored `models/` directory. Pass `--planner-model` and `--conch-model` to reuse existing checkpoints.

## Offline smoke test

Use an existing CAMELYON16 data directory or download the two-slide smoke subset (2.79 GiB).

~~~bash
python deployment/medpsy_wsi_laptop_demo/download_slides.py --scope smoke --dest "$HOME/data/camelyon16-test"
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medpsy --gpt-prompt-style crop-ids --data "$HOME/data/camelyon16-test" --output runs/medpsy-cap500-smoke --cache cache/camelyon16-medpsy-cap500-w8a8 --smoke-test
~~~

The smoke test makes zero API calls. `dry_run.json` records the question, request text, and image hashes.

## Rebuild retrieval and run the official test set

The test-only download contains 129 images, 129 masks, the reference CSV, and the data license. It totals 208.42 GiB and supports `--plan` before downloading. Skip the download if you already have the test data.

~~~bash
python deployment/medpsy_wsi_laptop_demo/download_slides.py --scope test --dest "$HOME/data/camelyon16-test"
~~~

~~~bash
python code/training_free/evaluate_camelyon16.py --planner medpsy --gpt-prompt-style crop-ids --data "$HOME/data/camelyon16-test" --output runs/medpsy-cap500-test --cache cache/camelyon16-medpsy-cap500-w8a8 --gpt
~~~

The sampler uses an origin-aligned 1024 × 1024 grid, a 50% tissue threshold, and a spatial cap of 500 candidates. MedPsy plans once for the cohort. CONCH-Z ranks the candidates against the five cues and retains up to eight distinct crops. Tumor masks are used for overlap scoring after selection. To run retrieval alone, use `--retrieval-only` in place of `--gpt`.

Live mode uses `gpt-5.4-mini-2026-03-17`, with up to 129 billable calls. It uses a hidden key prompt or an existing `OPENAI_API_KEY`. `--budget-usd` defaults to $0.60 of estimated API usage with a $0.02 reserve before each request. Rerunning with the same settings and output directory resumes from completed records. Use a fresh cache and output directory when switching to the 500-candidate benchmark. The `gpt/summary.json` output includes accuracy, F1, sensitivity, specificity, the confusion matrix, and cited-mask overlap. Fresh model generations and GPT answers can differ across runs.

## Patch-reference accuracy

The benchmark scores the crop IDs returned in GPT's structured output using their saved tumor-mask overlap.

```text
patch_reference_accuracy = correct_patch_ref / all_patch_ref
```

A reference matches when a YES answer cites a crop with at least one annotated tumor pixel, or when a NO answer cites a crop with zero annotated tumor pixels. All cited crop IDs in valid YES and NO responses count, including references from incorrect slide predictions. Responses without citations contribute zero references. The score is undefined when the denominator is zero.

The 500-candidate run recorded 638/704 matching references (90.6%). YES responses accounted for 146/181 (80.7%) and NO responses for 492/523 (94.1%). `gpt/summary.json` stores the counts, overall accuracy, and YES/NO breakdown under `patch_reference_accuracy`. This metric measures agreement between the citation and the tumor annotation. Evaluation of the written visual claims requires separate review.

## Replay the exact archived crops

If you have the original MedPsy retrieval CSV and the matching historical GPT output directory, the replay reconstructs each crop from its saved coordinates and verifies the JPEG hash before making a fresh GPT call. It uses the same generic instruction with crop IDs. This route uses the saved retrieval, so it runs without model weights or a GPU.

~~~bash
python code/training_free/requery_archived_crops.py --data "$HOME/data/camelyon16-test" --ranked-patches "$ARCHIVED_TOP8_CSV" --baseline-gpt "$ARCHIVED_GPT_DIR" --output runs/medpsy-crop-ids-replay --gpt
~~~

Set `ARCHIVED_TOP8_CSV` to `top8_patches.csv` from the original retrieval and `ARCHIVED_GPT_DIR` to the matching original GPT directory with `run.json` and `responses/`. Use `--smoke-test` to verify example packets offline. Request hashes and archived results stay local.
