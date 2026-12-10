"""VidiFun core: run open-source Wan video models locally (e.g. on a Colab GPU).

The Colab notebook embeds this file verbatim (see tools/build_notebook.py), so
keep it dependency-light and self-contained.

Memory strategy
---------------
Wan models use a large UMT5-XXL text encoder (~11 GB in bf16). Loading it next to
the video transformer does not fit on a free Colab T4 (15 GB VRAM, 12 GB RAM).
So generation runs in two stages:

1. Load only the tokenizer + text encoder, turn the prompts into embeddings,
   then free the encoder. Embeddings are cached, so re-running the same prompt
   skips this stage.
2. Load the video transformer + VAE (once, kept between runs) and denoise from
   the cached embeddings. The weights go straight to the GPU when they fit,
   otherwise diffusers' model CPU offload swaps them in as needed.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import torch

# --------------------------------------------------------------------------------------
# Model presets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Preset:
    repo: str
    label: str
    weights_gb: float  # bf16 transformer(s) + fp32 VAE in memory, used to decide GPU placement
    download_gb: float  # first-run download (the Hub stores most weights in fp32)
    fps: int
    num_frames: int  # must be 4k+1
    steps: int
    guidance: float
    guidance_2: float | None  # second (low-noise) expert of Wan2.2 A14B
    sizes: dict = field(default_factory=dict)  # quality -> aspect -> (width, height)
    image_to_video: bool = False
    min_vram_gb: float = 0.0  # below this even CPU offload is unlikely to work
    min_ram_gb: float = 0.0  # system RAM needed when the weights must be offloaded


PRESETS: dict[str, Preset] = {
    "wan2.2-5b": Preset(
        repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        label="Wan 2.2 TI2V 5B: 720p @ 24 fps, text or image to video (L4 / A100)",
        weights_gb=13.0,
        download_gb=34,
        fps=24,
        num_frames=121,  # 5 s
        steps=50,
        guidance=5.0,
        guidance_2=None,
        # The VAE downsamples 16x and the transformer patch is 2: sides must be multiples of 32.
        sizes={
            "max": {"16:9": (1280, 704), "9:16": (704, 1280), "1:1": (960, 960)},
            "draft": {"16:9": (832, 480), "9:16": (480, 832), "1:1": (640, 640)},
        },
        image_to_video=True,
        min_vram_gb=14,
        min_ram_gb=20,  # offloading keeps ~13 GB of weights in RAM: too much for a free T4 runtime
    ),
    "wan2.1-1.3b": Preset(
        repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        label="Wan 2.1 T2V 1.3B: 480p @ 16 fps, fastest (any GPU, free T4 OK)",
        weights_gb=3.5,
        download_gb=29,
        fps=16,
        num_frames=81,  # 5 s
        steps=40,
        guidance=5.0,
        guidance_2=None,
        # VAE 8x * patch 2: multiples of 16.
        sizes={
            "max": {"16:9": (832, 480), "9:16": (480, 832), "1:1": (624, 624)},
            "draft": {"16:9": (640, 368), "9:16": (368, 640), "1:1": (512, 512)},
        },
        min_vram_gb=8,
        min_ram_gb=6,
    ),
    "wan2.2-a14b": Preset(
        repo="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        label="Wan 2.2 T2V A14B: best quality 720p @ 16 fps (A100 / H100, needs High-RAM)",
        weights_gb=58.5,
        download_gb=126,
        fps=16,
        num_frames=81,  # 5 s
        steps=40,
        guidance=4.0,
        guidance_2=3.0,
        sizes={
            "max": {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (960, 960)},
            "draft": {"16:9": (832, 480), "9:16": (480, 832), "1:1": (624, 624)},
        },
        min_vram_gb=38,
        min_ram_gb=70,
    ),
}

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, "
    "messy background, three legs, many people in the background, walking backwards"
)

MAX_SEQUENCE_LENGTH = 512  # Wan's text context length

# --------------------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------------------


@dataclass
class Hardware:
    device: str
    gpu_name: str
    vram_gb: float
    ram_gb: float
    bf16_native: bool


def detect_hardware() -> Hardware:
    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return Hardware(
            device="cuda",
            gpu_name=props.name,
            vram_gb=props.total_memory / 1024**3,
            ram_gb=ram_gb,
            bf16_native=props.major >= 8,  # Ampere (A100, L4) and newer
        )
    return Hardware(device="cpu", gpu_name="none", vram_gb=0.0, ram_gb=ram_gb, bf16_native=False)


def describe_hardware(hw: Hardware) -> str:
    if hw.device != "cuda":
        return f"No GPU found (RAM {hw.ram_gb:.0f} GB). In Colab: Runtime > Change runtime type > GPU."
    return f"GPU: {hw.gpu_name} | VRAM {hw.vram_gb:.0f} GB | RAM {hw.ram_gb:.0f} GB | bf16 native: {hw.bf16_native}"


def recommend_preset(hw: Hardware) -> str:
    if hw.vram_gb >= 70 and hw.ram_gb >= PRESETS["wan2.2-a14b"].min_ram_gb:
        return "wan2.2-a14b"
    if hw.vram_gb >= 20:
        return "wan2.2-5b"
    return "wan2.1-1.3b"


def resolve_dtypes(hw: Hardware, precision: str = "auto") -> tuple[torch.dtype, torch.dtype]:
    """Return (text_encoder_dtype, transformer_dtype).

    The T5 text encoder overflows in fp16, so it always runs in bf16 (emulated, but
    working, on pre-Ampere GPUs like the T4). The transformer uses fp16 on GPUs
    without native bf16, because emulated bf16 is several times slower there.
    """
    if hw.device != "cuda":
        return torch.float32, torch.float32
    if precision == "bf16":
        return torch.bfloat16, torch.bfloat16
    if precision == "fp16":
        return torch.bfloat16, torch.float16
    return torch.bfloat16, (torch.bfloat16 if hw.bf16_native else torch.float16)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# --------------------------------------------------------------------------------------
# Stage 1: prompt -> embeddings
# --------------------------------------------------------------------------------------

_EMBED_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
TEXT_ENCODER_GB = 11.5  # UMT5-XXL encoder in bf16


def _embed_key(repo: str, prompt: str, negative_prompt: str, dtype: torch.dtype) -> tuple:
    return (repo, prompt, negative_prompt, str(dtype))


def encode_prompts(
    repo: str, prompt: str, negative_prompt: str, hw: Hardware, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt + negative prompt with Wan's UMT5 encoder, then unload it.

    Returns CPU tensors; results are cached per (repo, prompt, negative, dtype).
    """
    key = _embed_key(repo, prompt, negative_prompt, dtype)
    if key in _EMBED_CACHE:
        print("Text encoder: reusing cached prompt embeddings.")
        return _EMBED_CACHE[key]

    from diffusers import WanPipeline
    from transformers import AutoTokenizer, UMT5EncoderModel

    t0 = time.time()
    print("Text encoder: loading UMT5 ...")
    tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        repo, subfolder="text_encoder", dtype=dtype, device_map=hw.device, low_cpu_mem_usage=True
    )
    text_encoder.eval()

    # A pipeline holding only the tokenizer + encoder, so we reuse Wan's exact
    # prompt cleaning, padding and truncation logic.
    encoder_pipe = WanPipeline(tokenizer=tokenizer, text_encoder=text_encoder, vae=None, scheduler=None)
    with torch.inference_mode():
        prompt_embeds, negative_embeds = encoder_pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            device=torch.device(hw.device),
            dtype=dtype,
        )
    result = (prompt_embeds.cpu(), negative_embeds.cpu())

    del encoder_pipe, text_encoder, tokenizer, prompt_embeds, negative_embeds
    free_memory()

    _EMBED_CACHE.clear()  # keep only the latest prompt, embeddings are small but no need to hoard
    _EMBED_CACHE[key] = result
    print(f"Text encoder: done in {time.time() - t0:.0f}s, unloaded.")
    return result


# --------------------------------------------------------------------------------------
# Stage 2: video model
# --------------------------------------------------------------------------------------

_PIPE_CACHE: dict[str, object] = {}


def _fits_on_gpu(preset: Preset, hw: Hardware, width: int, height: int, num_frames: int) -> bool:
    if hw.device != "cuda":
        return False
    # Rough activation headroom: grows with the number of latent tokens.
    tokens = (width // 16) * (height // 16) * ((num_frames - 1) // 4 + 1)
    headroom_gb = 4.0 + tokens / 10_000
    return preset.weights_gb + headroom_gb <= hw.vram_gb


def unload_pipeline() -> None:
    _PIPE_CACHE.clear()
    free_memory()


def load_pipeline(
    preset: Preset,
    hw: Hardware,
    dtype: torch.dtype,
    width: int,
    height: int,
    num_frames: int,
    image_to_video: bool = False,
):
    """Load (or reuse) the transformer + VAE for `preset`, without the text encoder."""
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

    on_gpu = _fits_on_gpu(preset, hw, width, height, num_frames)
    placement = "gpu" if on_gpu else ("offload" if hw.device == "cuda" else "cpu")
    base_key = f"{preset.repo}|{dtype}|{placement}"

    base = _PIPE_CACHE.get("base")
    if base is None or _PIPE_CACHE.get("base_key") != base_key:
        unload_pipeline()
        if hw.device == "cuda" and hw.vram_gb < preset.min_vram_gb:
            print(
                f"WARNING: {preset.repo} usually needs >= {preset.min_vram_gb:.0f} GB VRAM, this GPU has "
                f"{hw.vram_gb:.0f} GB. Expect out-of-memory errors; pick a smaller model or 'draft' quality."
            )
        if placement == "offload" and hw.ram_gb < preset.min_ram_gb:
            print(
                f"WARNING: offloading {preset.repo} needs ~{preset.min_ram_gb:.0f} GB system RAM, this runtime "
                f"has {hw.ram_gb:.0f} GB. The runtime may crash; use a High-RAM runtime or a smaller model."
            )

        t0 = time.time()
        print(
            f"Video model: loading {preset.repo} ({str(dtype).replace('torch.', '')}, placement: {placement}). "
            f"The first run downloads ~{preset.download_gb} GB ..."
        )
        device_map = hw.device if on_gpu else None
        # The Wan VAE is only numerically clean in fp32.
        vae = AutoencoderKLWan.from_pretrained(
            preset.repo, subfolder="vae", dtype=torch.float32, device_map=device_map
        )
        base = WanPipeline.from_pretrained(
            preset.repo,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            dtype=dtype,
            device_map=device_map,
        )
        if hw.device == "cuda" and hw.vram_gb < 40:
            base.vae.enable_tiling()  # decode in tiles: big VRAM saving, tiny quality cost
        base.set_progress_bar_config(desc="Denoising")
        _PIPE_CACHE.update(base=base, base_key=base_key, placement=placement, active=None)
        print(f"Video model: ready in {time.time() - t0:.0f}s.")

    if image_to_video:
        pipe = _PIPE_CACHE.get("i2v")
        if pipe is None:
            # Same weights as the text-to-video pipeline, so no extra memory. Built by hand
            # rather than with from_pipe(), which would cast every shared weight to float32.
            pipe = WanImageToVideoPipeline(
                tokenizer=None,
                text_encoder=None,
                vae=base.vae,
                scheduler=base.scheduler,
                transformer=base.transformer,
                transformer_2=base.transformer_2,
                boundary_ratio=base.config.boundary_ratio,
                expand_timesteps=base.config.expand_timesteps,
            )
            pipe.set_progress_bar_config(desc="Denoising")
            _PIPE_CACHE["i2v"] = pipe
    else:
        pipe = base

    # Offload hooks live on the shared modules and are tied to one pipeline object,
    # so (re)install them whenever the active pipeline changes.
    if _PIPE_CACHE["placement"] == "offload" and _PIPE_CACHE.get("active") is not pipe:
        pipe.enable_model_cpu_offload()
    _PIPE_CACHE["active"] = pipe
    return pipe


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------


def snap_num_frames(seconds: float, fps: int) -> int:
    """Frames for `seconds` of video, snapped to Wan's 4k+1 requirement."""
    frames = max(5, int(round(seconds * fps)))
    return int(round((frames - 1) / 4)) * 4 + 1


def fit_image_size(image, max_width: int, max_height: int, multiple: int) -> tuple[int, int]:
    """Largest (w, h) keeping the image's aspect ratio within max_width*max_height pixels."""
    max_area = max_width * max_height
    aspect = image.height / image.width
    height = int(np.sqrt(max_area * aspect)) // multiple * multiple
    width = int(np.sqrt(max_area / aspect)) // multiple * multiple
    return max(width, multiple), max(height, multiple)


@dataclass
class Job:
    preset: str = "wan2.2-5b"
    prompt: str = ""
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    quality: str = "max"  # "max" or "draft"
    aspect: str = "16:9"
    seconds: float | None = None  # None -> preset default
    steps: int | None = None
    guidance: float | None = None
    seed: int = -1  # -1 -> random
    image_path: str | None = None  # image-to-video (Wan 2.2 5B only)
    precision: str = "auto"
    output_dir: str = "outputs"
    crf: int = 16  # H.264 quality: lower = better/larger, 14-18 is visually lossless


def generate(job: Job, hw: Hardware | None = None) -> dict:
    """Run one text/image-to-video generation. Returns a dict with the output path and settings."""
    from PIL import Image

    hw = hw or detect_hardware()
    if job.preset not in PRESETS:
        raise ValueError(f"Unknown preset {job.preset!r}. Choose one of: {', '.join(PRESETS)}")
    preset = PRESETS[job.preset]
    if not job.prompt.strip():
        raise ValueError("Write a prompt first.")

    image = None
    if job.image_path:
        if not preset.image_to_video:
            raise ValueError(f"{job.preset} is text-to-video only. Use 'wan2.2-5b' for image-to-video.")
        image = Image.open(job.image_path).convert("RGB")

    width, height = preset.sizes[job.quality][job.aspect]
    num_frames = preset.num_frames if job.seconds is None else snap_num_frames(job.seconds, preset.fps)
    steps = job.steps or preset.steps
    guidance = job.guidance if job.guidance is not None else preset.guidance
    seed = job.seed if job.seed >= 0 else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF

    te_dtype, tr_dtype = resolve_dtypes(hw, job.precision)

    # Stage 1 normally runs before the video model is loaded, so the two never share
    # memory. On later runs with a new prompt the video model may already sit on the
    # GPU; if UMT5 (~11 GB) would not fit next to it, unload the video model first.
    if _embed_key(preset.repo, job.prompt, job.negative_prompt, te_dtype) not in _EMBED_CACHE:
        resident_on_gpu = "|gpu" in str(_PIPE_CACHE.get("base_key"))
        if resident_on_gpu and preset.weights_gb + TEXT_ENCODER_GB + 2 > hw.vram_gb:
            print("Unloading the video model to make room for the text encoder ...")
            unload_pipeline()
    prompt_embeds, negative_embeds = encode_prompts(preset.repo, job.prompt, job.negative_prompt, hw, te_dtype)

    pipe = load_pipeline(preset, hw, tr_dtype, width, height, num_frames, image_to_video=image is not None)

    if image is not None:
        multiple = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
        width, height = fit_image_size(image, width, height, multiple)
        image = image.resize((width, height), Image.LANCZOS)

    kwargs = dict(
        prompt_embeds=prompt_embeds.to(hw.device),
        negative_prompt_embeds=negative_embeds.to(hw.device),
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        output_type="np",
    )
    if preset.guidance_2 is not None:
        kwargs["guidance_scale_2"] = preset.guidance_2
    if image is not None:
        kwargs["image"] = image

    print(
        f"Generating {width}x{height}, {num_frames} frames ({num_frames / preset.fps:.1f}s @ {preset.fps} fps), "
        f"{steps} steps, guidance {guidance}, seed {seed}"
    )
    t0 = time.time()
    with torch.inference_mode():
        frames = pipe(**kwargs).frames[0]
    elapsed = time.time() - t0

    os.makedirs(job.output_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(job.output_dir, f"vidifun_{job.preset}_{stamp}_seed{seed}.mp4")
    n = 2
    while os.path.exists(path):
        path = os.path.join(job.output_dir, f"vidifun_{job.preset}_{stamp}_seed{seed}_{n}.mp4")
        n += 1
    write_video(frames, path, preset.fps, crf=job.crf)
    print(f"Done in {elapsed / 60:.1f} min -> {path}")
    free_memory()
    return dict(
        path=path, seed=seed, width=width, height=height, num_frames=num_frames, fps=preset.fps,
        steps=steps, guidance=guidance, seconds_taken=elapsed,
    )


# --------------------------------------------------------------------------------------
# Video files
# --------------------------------------------------------------------------------------


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def write_video(frames, path: str, fps: int, crf: int = 16) -> str:
    """Encode float [0,1] or uint8 frames (N, H, W, 3) as high-quality H.264 MP4."""
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = (np.clip(frames, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    n, h, w, c = frames.shape
    if c != 3:
        raise ValueError(f"Expected RGB frames, got shape {frames.shape}")
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", path,
    ]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    return path


def enhance_video(
    path: str, target_height: int = 0, fps_multiplier: int = 1, crf: int = 16
) -> str:
    """Optional ffmpeg post-processing: motion-interpolate to a higher frame rate and/or
    Lanczos-upscale with light sharpening. Returns the new file's path.

    This is classic signal processing, not AI: it smooths playback and fits a 1080p
    screen, but it cannot add real detail. Interpolation can smear fast motion.
    """
    if target_height <= 0 and fps_multiplier <= 1:
        return path
    filters = []
    if fps_multiplier > 1:
        probe = subprocess.run(
            [_ffmpeg(), "-i", path], capture_output=True, text=True
        ).stderr
        fps = 24
        for token in probe.split(","):
            if token.strip().endswith(" fps"):
                fps = float(token.strip().split()[0])
                break
        filters.append(f"minterpolate=fps={fps * fps_multiplier:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
    if target_height > 0:
        filters.append(f"scale=-2:{target_height}:flags=lanczos")
        filters.append("unsharp=5:5:0.6:5:5:0.0")
    stem, _ = os.path.splitext(path)
    out = (f"{stem}_enhanced{'_' + str(target_height) + 'p' if target_height else ''}"
           f"{'_x' + str(fps_multiplier) + 'fps' if fps_multiplier > 1 else ''}.mp4")
    cmd = [
        _ffmpeg(), "-y", "-loglevel", "error", "-i", path, "-vf", ",".join(filters),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", out,
    ]
    subprocess.run(cmd, check=True)
    return out
