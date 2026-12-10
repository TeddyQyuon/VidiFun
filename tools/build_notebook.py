"""Build VidiFun_Colab.ipynb, embedding vidifun_core.py so the notebook is self-contained.

Run after editing vidifun_core.py:   python tools/build_notebook.py
"""

from __future__ import annotations

import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = open(os.path.join(ROOT, "vidifun_core.py"), encoding="utf-8").read()

# Versions the notebook was tested against (see tests/). Colab's preinstalled torch is kept.
PIP_PACKAGES = "diffusers==0.43.0 transformers==5.27.0 accelerate ftfy sentencepiece imageio-ffmpeg"

INTRO = """\
# 🎬 VidiFun: high-quality AI video, generated locally on a Colab GPU

This notebook runs the open-source **Wan** video models (Apache-2.0) directly on the Colab GPU with 🤗 `diffusers`.
No API keys or paid services: the weights are downloaded once per session and everything runs on your runtime.

**1. Pick a GPU:** *Runtime → Change runtime type → GPU*, then run the cells top to bottom.

| Model (`model` setting) | Output | Colab GPU | First download | Speed |
|---|---|---|---|---|
| `wan2.1-1.3b` | 480p, 16 fps, text→video | **T4 (free tier)** and up | ~29 GB | fastest |
| `wan2.2-5b` | **720p, 24 fps**, text→video **and image→video** | **L4 / A100** (T4 only with High-RAM, `draft`) | ~34 GB | medium |
| `wan2.2-a14b` | 720p, 16 fps, best detail & motion | **A100 / H100 with High-RAM** | ~126 GB | slowest |

`auto` picks the best model your GPU can run. Expect minutes, not seconds, per clip: video diffusion is heavy.
Use `draft` quality while you try out prompts.

**2. Run each cell in order.** Setup takes a few minutes; the first generation also downloads the model (see table: Colab downloads fast, but the A14B model takes a while).
After that you can change the prompt and re-run only the **Generate** cell: the model stays loaded.
"""

CHECK_INSTALL = f"""\
#@title 1️⃣ Check GPU & install (≈2 min)
import subprocess, sys

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
if gpu.returncode != 0:
    raise SystemExit("❌ No GPU. Go to Runtime → Change runtime type → pick a GPU (T4, L4 or A100), then run again.")
print("✅ GPU:", gpu.stdout.strip())

!pip install -q {PIP_PACKAGES}
!apt-get -qq install -y ffmpeg > /dev/null 2>&1 || true
print("✅ Installed. If you are told to restart the session, do so and run this cell again.")
"""

assert "'''" not in CORE and not CORE.endswith("\\"), "core must be embeddable in a raw triple-quoted string"
WRITE_CORE = (
    "#@title 2️⃣ Load the VidiFun engine (just run it, no settings here)\n"
    "CORE_SOURCE = r'''" + CORE + "'''\n"
    "with open(\"vidifun_core.py\", \"w\", encoding=\"utf-8\") as f:\n"
    "    f.write(CORE_SOURCE)\n"
    "print(\"✅ vidifun_core.py ready\")\n"
)

IMPORT_CORE = """\
#@title 3️⃣ Detect hardware
import importlib, vidifun_core as vc
importlib.reload(vc)

hw = vc.detect_hardware()
print(vc.describe_hardware(hw))
print("Recommended model:", vc.recommend_preset(hw), "→", vc.PRESETS[vc.recommend_preset(hw)].label)
"""

GENERATE = """\
#@title 4️⃣ Generate a video  (re-run this cell for every new video)
#@markdown **Describe the shot.** Be concrete: subject, action, setting, lighting, camera move, style.
prompt = "A golden retriever runs along a misty beach at sunrise, waves rolling in, warm backlight, slow-motion tracking shot, shallow depth of field, cinematic, highly detailed"  #@param {type:"string"}
negative_prompt = ""  #@param {type:"string"}
#@markdown *(empty = a well-tested default that removes blur, artifacts and text overlays)*

#@markdown ---
#@markdown **Model & quality**
model = "auto"  #@param ["auto", "wan2.2-5b", "wan2.1-1.3b", "wan2.2-a14b"]
quality = "max"  #@param ["max", "draft"]
#@markdown `max` = native resolution (720p for Wan 2.2), `draft` = 480p, ~2-3x faster, good for testing prompts.
aspect_ratio = "16:9"  #@param ["16:9", "9:16", "1:1"]
duration_seconds = 5  #@param {type:"slider", min:1, max:8, step:0.5}
#@markdown Clips longer than ~5 s need more VRAM and tend to lose coherence.

#@markdown ---
#@markdown **Image → video** (Wan 2.2 5B only; `auto` switches to it). Path to a file you uploaded in the 📁 panel, or an https URL.
start_image = ""  #@param {type:"string"}
upload_start_image = False  #@param {type:"boolean"}

#@markdown ---
#@markdown **Advanced** (0 = model default)
steps = 0  #@param {type:"integer"}
guidance_scale = 0  #@param {type:"number"}
seed = -1  #@param {type:"integer"}
#@markdown seed -1 = random. Reuse a printed seed to reproduce or refine a video you like.
precision = "auto"  #@param ["auto", "bf16", "fp16"]

#@markdown ---
#@markdown **Finishing** (classic ffmpeg, not AI: smoother playback / 1080p screen size, no new detail)
upscale_to_1080p = False  #@param {type:"boolean"}
double_frame_rate = False  #@param {type:"boolean"}
save_to_google_drive = False  #@param {type:"boolean"}

import os, shutil, urllib.request
from IPython.display import Video, display

image_path = None
if upload_start_image:
    from google.colab import files
    uploaded = files.upload()
    if uploaded:
        image_path = os.path.abspath(next(iter(uploaded)))
elif start_image.strip():
    image_path = start_image.strip()
    if image_path.startswith(("http://", "https://")):
        os.makedirs("inputs", exist_ok=True)
        local = os.path.join("inputs", "start_image" + (os.path.splitext(image_path.split("?")[0])[1] or ".png"))
        urllib.request.urlretrieve(image_path, local)
        image_path = local
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Start image not found: {image_path}")

chosen = model
if chosen == "auto":
    chosen = "wan2.2-5b" if image_path else vc.recommend_preset(hw)
    if chosen == "wan2.2-5b" and hw.vram_gb < 20:
        if hw.ram_gb < vc.PRESETS[chosen].min_ram_gb:
            raise SystemExit(
                "❌ Image → video uses Wan 2.2 5B, which does not fit this runtime "
                f"({hw.vram_gb:.0f} GB VRAM, {hw.ram_gb:.0f} GB RAM). Switch to an L4 or A100 GPU, "
                "or a High-RAM T4 runtime (Colab Pro), or clear start_image for text → video.")
        if quality == "max":
            print("ℹ️ Small GPU: using 'draft' (480p) for Wan 2.2 5B. Set model explicitly to force 720p.")
            quality = "draft"

job = vc.Job(
    preset=chosen,
    prompt=prompt,
    negative_prompt=negative_prompt.strip() or vc.DEFAULT_NEGATIVE_PROMPT,
    quality=quality,
    aspect=aspect_ratio,
    seconds=float(duration_seconds),
    steps=int(steps) or None,
    guidance=float(guidance_scale) or None,
    seed=int(seed),
    image_path=image_path,
    precision=precision,
    output_dir="outputs",
)
print("Model:", vc.PRESETS[chosen].label)
result = vc.generate(job, hw)
final_path = result["path"]

if upscale_to_1080p or double_frame_rate:
    print("Finishing with ffmpeg ...")
    final_path = vc.enhance_video(final_path, target_height=1080 if upscale_to_1080p else 0,
                                  fps_multiplier=2 if double_frame_rate else 1)

if save_to_google_drive:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs("/content/drive/MyDrive/VidiFun", exist_ok=True)
    for p in {result["path"], final_path}:
        shutil.copy(p, "/content/drive/MyDrive/VidiFun/")
    print("Saved to Google Drive → MyDrive/VidiFun")

print(f"\\n🎬 {final_path}  |  seed {result['seed']}  |  {result['width']}x{result['height']}, "
      f"{result['num_frames']} frames @ {result['fps']} fps")
display(Video(final_path, embed=True, width=min(result["width"], 960)))
"""

DOWNLOAD = """\
#@title 5️⃣ Download the last video
from google.colab import files
files.download(final_path)
"""

GALLERY = """\
#@title 🗂️ (Optional) List all videos from this session
import glob, os
for p in sorted(glob.glob("outputs/*.mp4")):
    print(f"{os.path.getsize(p) / 1e6:6.1f} MB  {p}")
"""

FREE = """\
#@title 🧹 (Optional) Free GPU memory, e.g. before switching to a bigger model
vc.unload_pipeline()
print("Video model unloaded.")
"""

TIPS = """\
## Tips for high-quality results

* **Write prompts like a shot description**, 1-3 sentences: *subject + action + setting + lighting + camera + style*.
  e.g. *"Close-up of an old fisherman mending a net on a wooden dock, golden hour light, gentle handheld camera, 35 mm film look, fine detail."*
* **Explore in `draft`, finish in `max`.** Find a prompt + seed you like at 480p, then re-run with the same seed at `max`.
  (The composition can shift between resolutions, but usually stays close.)
* **Image → video gives the most control**: make a great still (photo or any image generator), then animate it with Wan 2.2 5B
  and describe the motion in the prompt.
* **Steps:** defaults (40-50) are the quality sweet spot. 25-30 is faster with slightly softer detail.
* **Guidance:** 4-6 works best. Higher sticks closer to the prompt but can over-saturate.
* **Out of memory?** Use `draft`, a shorter duration, or a smaller model; or run 🧹 and try again.
* **Runtime crashed while loading?** The runtime ran out of system RAM: choose a smaller model or a High-RAM runtime.
* Models: [Wan 2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers),
  [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers),
  [Wan 2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) (Apache-2.0). Use them responsibly.
"""


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "name": "VidiFun_Colab.ipynb"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    core_cell = nbf.v4.new_code_cell(WRITE_CORE)
    core_cell.metadata = {"cellView": "form"}
    cells = [
        nbf.v4.new_markdown_cell(INTRO),
        nbf.v4.new_code_cell(CHECK_INSTALL),
        core_cell,
        nbf.v4.new_code_cell(IMPORT_CORE),
        nbf.v4.new_code_cell(GENERATE),
        nbf.v4.new_code_cell(DOWNLOAD),
        nbf.v4.new_code_cell(GALLERY),
        nbf.v4.new_code_cell(FREE),
        nbf.v4.new_markdown_cell(TIPS),
    ]
    for c in cells:
        c.pop("id", None)
        if c.cell_type == "code" and "cellView" not in c.metadata:
            c.metadata = {"cellView": "form"} if c.source.startswith("#@title") else {}
    nb.cells = cells
    nb.nbformat_minor = 0
    return nb


if __name__ == "__main__":
    out = os.path.join(ROOT, "VidiFun_Colab.ipynb")
    nbf.write(build(), out)
    print("wrote", out)
