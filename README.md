# Edge-Deployed Whole Slide Image Classification with Selective GPT Querying

Reproduce two binary CAMELYON16 whole-slide classification pipelines. The supervised pipeline ranks crops with a CONCH-Z feature MLP and selectively calls GPT. The training-free benchmark ranks up to 500 candidates using MedPsy cues and CONCH-Z, then sends GPT a question and up to eight ID-labeled crops. The local browser demo provides an interactive version of the training-free workflow.

| Goal | Start here |
|---|---|
| Build the MLP patch dataset, train the ranker, and run gated evaluation | [Steps 1–6](#1-set-up-the-environment) |
| Run training-free MedPsy evaluation | [MedPsy benchmark guide](code/training_free/README.md) |
| Run the Windows or Linux browser demo | [Deployment guide](deployment/medpsy_wsi_laptop_demo/README.md) |

The tracked files contain source, documentation, and small download manifests. Slides, annotations, model weights, generated crops, caches, and API credentials belong in local storage. Follow the dataset and model access terms.

## 1. Set up the environment

Clone the repository and run the benchmark commands from its root in a Linux shell. Use an NVIDIA GPU with a compatible driver for the CUDA W8A8 calibration and test. The example pins the PyTorch and TorchVision pair used by the pipeline, with other Python dependencies in `requirements.txt`.

```bash
git clone https://github.com/PritomKumarPaul/wsi-selective-gpt-repro.git
cd wsi-selective-gpt-repro
```

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Pick local paths with enough disk space. Use the same variables in the following commands.

```bash
WORK_DIR="$HOME/wsi-reproduction"
DATA_DIR="$WORK_DIR/camelyon16"
MODELS_DIR="$WORK_DIR/models"
CACHE_DIR="$WORK_DIR/mlp-patches"
GATE_DIR="$WORK_DIR/mlp-validation-gate"
```

## 2. Download CAMELYON16

The [CAMELYON16 data](https://camelyon16.grand-challenge.org/Data/) downloader uses a pinned public-mirror manifest. A full download takes about 762 GB. Use the full data for the 200-slide MLP training split, 50-slide development-validation split, and 129-slide official test split. If you already have the same mirror layout, point `DATA_DIR` at it.

```bash
python code/legacy_repo/download_camelyon16_full.py --start --dest "$DATA_DIR" --workers 4
```

The command starts a background download. Check progress and wait for completion before preparing patches.

```bash
python code/legacy_repo/download_camelyon16_full.py --status --dest "$DATA_DIR"
```

Run verification after completion if you want to recheck the downloaded files.

```bash
python code/legacy_repo/download_camelyon16_full.py --verify --dest "$DATA_DIR"
```

To interrupt a download, use `--stop --dest "$DATA_DIR"`. The next `--start` keeps validated files and resumes the remaining work. The pipeline uses the mirror's `images/`, `masks/`, `annotations/`, `evaluation/reference.csv`, and `README.md` with the annotation-completeness list. The [MedPsy guide](code/training_free/README.md) also has commands for a two-slide smoke subset and a test-only download.

## 3. Download the Hugging Face models

Request access to [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z), sign in, and download the pinned CONCH-Z and [MedPsy](https://huggingface.co/qvac/MedPsy-1.7B) checkpoints. Use `--model conch` when running only the MLP workflow.

```bash
hf auth login
```

```bash
python deployment/medpsy_wsi_laptop_demo/prepare_models.py --models-dir "$MODELS_DIR"
```

The checkpoint directories are `$MODELS_DIR/conch-z` and `$MODELS_DIR/medpsy-1.7b`. The model preparation script pins their revisions.

## 4. Build the sampler and extract the MLP patch dataset

The patch preparation script creates the slide-level split before sampling crops. It excludes 20 development slides with incomplete tumor annotations, leaving 200 training and 50 validation slides. The plan command checks the split and required paths.

```bash
python code/legacy_repo/patch_fraction_regression.py plan \
  --data "$DATA_DIR" --model "$MODELS_DIR/conch-z" --output "$CACHE_DIR"
```

Run the sampler and encoder to produce the intermediate patch dataset.

```bash
python code/legacy_repo/patch_fraction_regression.py prepare \
  --data "$DATA_DIR" --model "$MODELS_DIR/conch-z" --output "$CACHE_DIR" \
  --seed 42 --positives 64 --negatives 64 --val-candidates 256 \
  --device cuda:0 --batch-size 8
```

The sampler estimates tissue on a thumbnail using HSV and morphological opening and closing. Training uses two 1024 × 1024 level-0 grids starting at `(0, 0)` and `(512, 512)`. It draws up to 64 zero-overlap crops per slide from grid positions with at least 50% estimated tissue. On tumor-positive training slides, a separate contour-guided pass adds up to 64 mask-overlapping crops. Development-validation locations come from the tissue-filtered grid, with a spatial shortlist of up to 256 candidates selected before reading the mask. Frozen FP32 CONCH-Z encodes each crop after its evaluation transform to 448 × 448. The fraction of annotated tumor pixels in the native crop is the MLP regression target.

| Artifact | Content |
|---|---|
| `$CACHE_DIR/manifest.json` | Slide split, labels, input model and sampler settings |
| `$CACHE_DIR/features/<slide>.npz` | `features` (768-D embedding per crop), `xy` (level-0 coordinates), `fraction` (tumor-mask coverage), and metadata |

The cache is the derived patch dataset used to train the MLP. `prepare` resumes from completed slide caches. Inspect its counts with:

```bash
python code/legacy_repo/inspect_mlp_patch_dataset.py --cache "$CACHE_DIR"
```

To see the actual sampled images for a slide, export a few crops and their coordinate/coverage CSV. Use a new output directory.

```bash
python code/legacy_repo/inspect_mlp_patch_dataset.py --cache "$CACHE_DIR" \
  --slide tumor_081 --export-dir "$WORK_DIR/patch-preview" --limit 8
```

See the [training details](docs/patch_coverage_mlp_training.md) for tissue filtering, mask coverage, and the split protocol.

## 5. Train the MLP and calibrate the GPT gate

Fit the `768 → 128 → 32 → 1` regression head from the saved embeddings. An inner 160/40 slide split selects the epoch count, then the code refits the MLP on all 200 training slides. The loss is slide-balanced weighted MSE on tumor-mask coverage.

```bash
python code/legacy_repo/train_patch_neural_head.py fit --head mlp \
  --cache "$CACHE_DIR" --output "$CACHE_DIR/neural_mlp_seed42" --device cpu
```

The output includes `model.pt` with the head and feature scaler, `run_config.json`, and validation results. Keep the `neural_mlp_seed42` path for the next two stages.

Calibrate the gate on the 50 development-validation slides using the inference sampler: one origin-aligned 1024-pixel grid, at least 50% estimated tissue, and up to 500 spatially distributed crops. This computes the maximum raw MLP score per slide using W8A8 CONCH-Z image features and the trained FP32 MLP.

```bash
python code/legacy_repo/recalibrate_quantized_mlp_gate.py \
  --training "$CACHE_DIR" --output "$GATE_DIR" --device cuda:0 --batch-size 8
```

Keep `gate.json`, `config.json`, and `scores.csv` together. Calibration uses the development-validation labels and makes zero GPT calls.

## 6. Evaluate on the official test split

The gated MLP evaluates 129 test slides. Slides above the validation cutoff send GPT the top eight image crops. This is a live, billable evaluation that prompts for the OpenAI key in the terminal. It saves resumable results in the requested output directory.

```bash
python code/legacy_repo/final_test_quantized_gate_top8_gpt.py \
  --training "$CACHE_DIR" --data "$DATA_DIR" --gate-file "$GATE_DIR/gate.json" \
  --output "$WORK_DIR/mlp-test" --device cuda:0 --batch-size 8
```

Read `summary.json` for aggregate metrics and `per_slide.csv` for decisions, scores, and timing.

For the training-free MedPsy comparison on the same split, install the quantization extra and run the generic crop-ID prompt configuration:

```bash
python -m pip install bitsandbytes==0.48.2
```

```bash
python code/training_free/evaluate_camelyon16.py --planner medpsy --gpt-prompt-style crop-ids \
  --data "$DATA_DIR" --planner-model "$MODELS_DIR/medpsy-1.7b" --conch-model "$MODELS_DIR/conch-z" \
  --output "$WORK_DIR/medpsy-cap500-test" --gpt
```

The 500-candidate MedPsy run achieved 107/129 correct (82.9%) and 74.4% tumor F1. The benchmark summary also reports patch-reference accuracy as `correct_patch_ref / all_patch_ref`. GPT responses can vary across live calls. [Benchmark guide and citation scoring rules](code/training_free/README.md#patch-reference-accuracy)

## Additional validation and random-crop baseline

For the matched MLP versus prompt-similarity validation study, first build the FP32 validation cache, then score both rankers on the same 500-cap, 50%-tissue shortlist.

```bash
python code/legacy_repo/validation_low_tissue_mlp_retrieval.py run \
  --training "$CACHE_DIR" --output "$WORK_DIR/validation-retrieval" --device cuda:0 --batch-size 8
```

```bash
python code/experiments/compare_prompt_mlp_retrieval_validation.py \
  --training-cache "$CACHE_DIR" --feature-cache "$WORK_DIR/validation-retrieval" \
  --prompts code/legacy_repo/prompts_camelyon16.json --output "$WORK_DIR/prompt-vs-mlp" --device cpu
```

The optional random-eight baseline samples eight eligible crops per slide and calls GPT for each of the default three seeds. It has a $6 estimated-usage guard and can make up to 387 calls.

```bash
python code/baselines/random8_gpt_baseline.py \
  --data "$DATA_DIR" --output "$WORK_DIR/random8-gpt" --seeds 1 2 3
```

## Local browser deployment

The [deployment guide](deployment/medpsy_wsi_laptop_demo/README.md) covers Windows Conda and CUDA setup, sample downloads, the CLI, and the browser app. In the browser you can preview a slide from a file picker or path, confirm a question, track progress, inspect GPT-cited crops, and save a result PNG and JSON.
