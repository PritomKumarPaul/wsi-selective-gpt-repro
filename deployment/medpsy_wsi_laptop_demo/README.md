# MedPsy WSI deployment demo

The demo takes a local H&E whole-slide image and a yes/no question. MedPsy generates visual search cues, CONCH-Z ranks slide crops, and GPT receives the question and up to eight 512 × 512 crops labeled by ID. GPT returns a yes/no answer, a short visual explanation, and cited patch IDs. The demo records setup, per-slide inference, and GPT timing in JSON. The local encoder computes all image embeddings at runtime and keeps them in memory.

## Windows installation

From a Miniconda Prompt, clone the repository and enter this directory.

~~~cmd
git clone https://github.com/PritomKumarPaul/wsi-selective-gpt-repro.git
~~~

~~~cmd
cd wsi-selective-gpt-repro\deployment\medpsy_wsi_laptop_demo
~~~

~~~cmd
conda create -n wsi_demo python=3.11 -y
~~~

~~~cmd
conda activate wsi_demo
~~~

Install the PyTorch and TorchVision builds for your hardware. The following Windows x64 pair ran a CUDA operation on an RTX 5070 Laptop GPU with NVIDIA driver 596.13. For another GPU or a CPU-only machine, use the official selector. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

~~~cmd
python -m pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url https://download.pytorch.org/whl/cu128
~~~

~~~cmd
python -m pip install -r requirements.txt
~~~

For NVIDIA quantized inference, install bitsandbytes and verify that PyTorch can compute on the GPU.

~~~cmd
python -m pip install bitsandbytes==0.48.2
~~~

~~~cmd
python -c "import torch; x=torch.ones(1, device='cuda'); print(torch.cuda.get_device_name(0)); print('GPU test:', (x+1).item())"
~~~

On Linux, use the same Python dependencies with the PyTorch build for your hardware. The benchmark reference environment uses PyTorch 2.5.1 and CUDA 12.1 on an A100. OpenSlide's native library is installed by the requirements on supported platforms.

## Download model weights and optional slides

Obtain access to [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z) under your own Hugging Face account. Sign in using a read token or the browser login when available. The default download fetches the pinned CONCH-Z and MedPsy checkpoints. It uses one worker with Xet disabled and reuses Hugging Face's download state on retry.

~~~cmd
hf auth login
~~~

~~~cmd
python prepare_models.py
~~~

For the sample runs, first review the local storage requirement. The three TIFFs total 4.28 GiB and the model weights take about 5.3 GiB. Downloads and Python package installation may require additional temporary space.

~~~cmd
python download_slides.py --plan
~~~

~~~cmd
python download_slides.py
~~~

The downloader writes the slides into the ignored local `slides` directory and verifies their checksums. If you already have the TIFFs, put or link them under `slides` with their original filenames, or choose them directly in the demo. [Slide metadata and checksums](slides/manifest.json) · [CAMELYON16 data](https://camelyon16.grand-challenge.org/Data/)

| Demo slide | Official reference label | File size |
|---|---|---:|
| `test_065.tif` | Tumor | 427.5 MiB |
| `test_062.tif` | Normal | 455.4 MiB |
| `test_069.tif` | Tumor | 3.41 GiB |

## Run in your browser

Start the local app in offline mode to check slide preview, cue generation, crop retrieval, and the outgoing request without API usage.

~~~cmd
python web_demo.py --device cuda:0 --precision quantized --open
~~~

To enable live GPT calls, use the following command. It uses your existing `OPENAI_API_KEY` environment variable or asks for the key with hidden input.

~~~cmd
python web_demo.py --device cuda:0 --precision quantized --live --open
~~~

The app opens with an empty slide preview. Choose **Choose a file** or **Local path**, preview the slide, enter a yes/no question, and select **Confirm & run**. In live mode, select **Ask GPT** to enable the API call for that run. The app shows the current step and elapsed time. **Cancel review** stops local work between processing batches. Once a GPT request has been submitted, allow it to finish before starting another review. The result shows selected crops, the answer, and any cited crop IDs. PNG and JSON exports are available in the app, and finished results are written under `runs/`.

## Run from the command line

**Smoke test on the smallest sample.** This runs fresh cue generation, WSI sampling, encoding, and ranking, then checks the GPT packet locally. It needs zero GPT calls.

~~~cmd
python wsi_demo.py auto --device cuda:0 --precision quantized --dry-run
~~~

**Run the smallest sample with GPT.** Live mode prompts for the OpenAI API key with hidden input, or uses an existing `OPENAI_API_KEY` environment variable.

~~~cmd
python wsi_demo.py auto --device cuda:0 --precision quantized
~~~

**Run your own slide and question.** Enter the WSI path and yes/no question when prompted, or pass `--image` and `--question`.

~~~cmd
python wsi_demo.py manual --device cuda:0 --precision quantized
~~~

**Time all three sample slides.** The script generates cues once for their shared question, then samples, encodes, and ranks each slide independently. Live mode makes one request per successfully prepared slide.

~~~cmd
python wsi_demo.py all --device cuda:0 --precision quantized
~~~

The default backend selects an available device and precision. Use `--device cpu --precision fp32` for a CPU run, or reduce `--batch-size` from 8 to 4 if GPU memory is limited. Use `--medpsy-model` and `--conch-model` to reuse locally downloaded checkpoints. Outputs go to `results` unless you set `--output`. Timings exclude API key entry and separate shared model/cue setup from each slide's processing and GPT round trip.

The GPT instruction is the same for every question. The question comes from `--question`, the manual prompt, or the standard example in automatic mode. Search cues stay in the local timing JSON. The default question and prompts were evaluated on CAMELYON16 H&E lymph-node slides. Manual mode accepts another yes/no question. Performance on other diseases or specimen types requires its own evaluation.
