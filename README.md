# VidiFun

Generate high-quality AI video **locally on a Google Colab GPU** with the open-source
[Wan](https://huggingface.co/Wan-AI) video models (Apache-2.0). No API keys or paid services: the models run on
your Colab runtime through 🤗 `diffusers`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TeddyQyuon/VidiFun/blob/main/VidiFun_Colab.ipynb)

## Quick start

1. Open `VidiFun_Colab.ipynb` in Colab (badge above, or *File → Upload notebook*).
2. *Runtime → Change runtime type → GPU* (T4 is free; L4 / A100 need Colab Pro or compute units).
3. Run the cells top to bottom, type your prompt into **4️⃣ Generate**, run it.
   Re-run only that cell for more videos: the model stays loaded.

## Models

| `model` | Output | Colab GPU | First download |
|---|---|---|---|
| `wan2.1-1.3b` | 480p, 16 fps, text→video | T4 (free) and up | ~29 GB |
| `wan2.2-5b` | **720p, 24 fps**, text→video **and image→video** | L4 / A100 (T4 only with High-RAM, at 480p) | ~34 GB |
| `wan2.2-a14b` | 720p, 16 fps, highest quality | A100 / H100 with High-RAM | ~126 GB |

`auto` picks the best model your GPU can run. Clips are ~5 s by default (up to 8 s).

## What the notebook does for quality and memory

- **Two-stage loading**: the 11 GB UMT5 text encoder runs on its own, then it is freed before the video model
  loads. That is what lets the 1.3B model fit a free T4 (15 GB VRAM, 12.7 GB RAM). Prompt embeddings are cached.
- Puts weights straight onto the GPU when they fit, otherwise uses diffusers' model CPU offload. VAE tiling is turned on for GPUs under 40 GB.
- The VAE runs in fp32 and the text encoder in bf16 (T5 overflows in fp16). The transformer runs in bf16 on Ampere+ GPUs, fp16 on a T4.
- Uses the model authors' recommended settings for resolution, frame count (4k+1), steps, guidance and negative prompt.
- Encodes high-bitrate H.264 (CRF 16, `yuv420p`, faststart), so it plays everywhere.
- Optional ffmpeg finishing: Lanczos upscale to 1080p and motion-interpolated 2× frame rate. These are classic filters, not AI: they cannot add detail.
- Optional save to Google Drive, and seeds for reproducible results.

## Repository layout

| Path | Purpose |
|---|---|
| `VidiFun_Colab.ipynb` | The Colab notebook (self-contained; generated) |
| `vidifun_core.py` | Generation engine: presets, two-stage loading, generation, video writing |
| `tools/build_notebook.py` | Regenerates the notebook, embedding `vidifun_core.py` |
| `tests/` | CPU tests that run the full pipeline and the notebook's cells against tiny random Wan models |

After editing `vidifun_core.py`, rebuild and test:

```bash
python tools/build_notebook.py
```

```bash
python tests/test_core_tiny.py && python tests/test_notebook.py
```

The tests need `torch diffusers==0.43.0 transformers==5.27.0 accelerate ftfy sentencepiece pillow nbformat` and `ffmpeg`.

## Testing status

The code path is tested end to end on CPU with tiny random Wan models that have the real architecture (text→video, image→video, caching,
MP4 output, finishing, and the notebook cells themselves). It has **not yet been run on a Colab GPU with the real
checkpoints**. The VRAM and RAM thresholds are estimates from the model sizes, so the first real runs may need small adjustments.
