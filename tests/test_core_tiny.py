"""End-to-end test of vidifun_core on CPU with tiny, randomly initialised Wan models.

It exercises the real code path (two-stage prompt encoding, pipeline loading with
the text encoder removed, text-to-video, image-to-video via from_pipe, MP4 writing
and ffmpeg enhancement) without downloading the real multi-GB checkpoints. The
output is noise, which is expected: only shapes, plumbing and files are checked.

Run:  python -m pytest tests/test_core_tiny.py -q     (or: python tests/test_core_tiny.py)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import vidifun_core as vc  # noqa: E402


def _tiny_tokenizer(path: str):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = "<pad> </s> <unk> a an the cat dog runs on beach at sunset slowly camera pans cinematic".split()
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    fast.save_pretrained(path)
    return fast


def _build_tiny_repo(root: str, expand_timesteps: bool) -> str:
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(0)
    repo = os.path.join(root, "tiny-ti2v" if expand_timesteps else "tiny-t2v")
    tokenizer = _tiny_tokenizer(os.path.join(repo, "tokenizer"))
    text_encoder = UMT5EncoderModel(
        UMT5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=37, num_layers=2, num_heads=4, pad_token_id=0)
    )
    vae = AutoencoderKLWan(
        base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True]
    )
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=32, num_layers=2, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
    )
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0)
    pipe = WanPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, vae=vae, scheduler=scheduler, transformer=transformer,
        expand_timesteps=expand_timesteps,
    )
    pipe.save_pretrained(repo)
    return repo


def _probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=width,height,nb_read_frames,r_frame_rate,pix_fmt", "-of", "json", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"][0]


def _tiny_preset(repo: str, i2v: bool) -> vc.Preset:
    return vc.Preset(
        repo=repo, label="tiny", weights_gb=0.01, download_gb=0, fps=8, num_frames=9, steps=2, guidance=5.0, guidance_2=None,
        sizes={"max": {"16:9": (64, 32), "9:16": (32, 64), "1:1": (32, 32)},
               "draft": {"16:9": (32, 16), "9:16": (16, 32), "1:1": (16, 16)}},
        image_to_video=i2v,
    )


def test_end_to_end():
    hw = vc.detect_hardware()
    assert hw.device == "cpu", "this test is meant for CPU"
    with tempfile.TemporaryDirectory() as root:
        vc.PRESETS["tiny-t2v"] = _tiny_preset(_build_tiny_repo(root, expand_timesteps=False), i2v=False)
        vc.PRESETS["tiny-ti2v"] = _tiny_preset(_build_tiny_repo(root, expand_timesteps=True), i2v=True)
        out_dir = os.path.join(root, "out")

        # Text-to-video
        job = vc.Job(preset="tiny-t2v", prompt="a cat runs on the beach at sunset", seed=7, output_dir=out_dir)
        r1 = vc.generate(job, hw)
        info = _probe(r1["path"])
        assert (info["width"], info["height"]) == (64, 32), info
        assert int(info["nb_read_frames"]) == 9, info
        assert info["pix_fmt"] == "yuv420p"
        assert r1["seed"] == 7

        # Same prompt again: embeddings and pipeline come from the caches.
        cached_pipe = vc._PIPE_CACHE["base"]
        r2 = vc.generate(vc.Job(preset="tiny-t2v", prompt=job.prompt, seed=7, output_dir=out_dir), hw)
        assert vc._PIPE_CACHE["base"] is cached_pipe
        assert r2["path"] != r1["path"], "outputs must never overwrite each other"
        # Same seed + same prompt -> identical video
        a = subprocess.run(["ffmpeg", "-v", "error", "-i", r1["path"], "-f", "rawvideo", "-"], capture_output=True).stdout
        b = subprocess.run(["ffmpeg", "-v", "error", "-i", r2["path"], "-f", "rawvideo", "-"], capture_output=True).stdout
        assert a == b

        # Duration override snaps to 4k+1 frames, draft quality, portrait.
        r3 = vc.generate(
            vc.Job(preset="tiny-t2v", prompt="a dog runs", seconds=1.6, quality="draft", aspect="9:16",
                   output_dir=out_dir), hw)
        info = _probe(r3["path"])
        assert (info["width"], info["height"]) == (16, 32), info
        assert int(info["nb_read_frames"]) == 13, info  # 1.6 s * 8 fps = 12.8 -> 13 = 4*3+1

        # Image-to-video with the Wan2.2 TI2V code path (expand_timesteps=True), with the
        # transformer in bf16 as on a real GPU: building the I2V pipeline must not
        # silently upcast the shared weights to float32.
        real_resolve = vc.resolve_dtypes
        vc.resolve_dtypes = lambda hw, precision="auto": (torch.float32, torch.bfloat16)
        img_path = os.path.join(root, "start.png")
        Image.fromarray((np.random.default_rng(0).random((48, 96, 3)) * 255).astype(np.uint8)).save(img_path)
        r4 = vc.generate(
            vc.Job(preset="tiny-ti2v", prompt="camera pans slowly", image_path=img_path, seed=1, output_dir=out_dir), hw)
        info = _probe(r4["path"])
        # 96x48 image (2:1) fitted into the 64x32 pixel budget, multiples of 16.
        assert (info["width"], info["height"]) == (64, 32), info
        assert vc._PIPE_CACHE["i2v"].config.expand_timesteps is True
        assert vc._PIPE_CACHE["base"].transformer.dtype == torch.bfloat16
        assert vc._PIPE_CACHE["base"].vae.dtype == torch.float32
        vc.resolve_dtypes = real_resolve

        # Image-to-video is refused for text-only presets.
        try:
            vc.generate(vc.Job(preset="tiny-t2v", prompt="a cat", image_path=img_path, output_dir=out_dir), hw)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass

        # ffmpeg enhancement: 2x frame rate + upscale.
        enhanced = vc.enhance_video(r1["path"], target_height=128, fps_multiplier=2)
        info = _probe(enhanced)
        assert info["height"] == 128 and info["width"] == 256, info
        assert info["r_frame_rate"] == "16/1", info


def test_helpers():
    assert vc.snap_num_frames(5, 16) == 81
    assert vc.snap_num_frames(5, 24) == 121
    assert vc.snap_num_frames(121 / 24, 24) == 121
    assert vc.snap_num_frames(0.1, 24) == 5
    for p in vc.PRESETS.values():
        if p.label == "tiny":
            continue
        assert (p.num_frames - 1) % 4 == 0
        mult = 32 if "TI2V-5B" in p.repo else 16
        for sizes in p.sizes.values():
            for w, h in sizes.values():
                assert w % mult == 0 and h % mult == 0, (p.repo, w, h)


if __name__ == "__main__":
    test_helpers()
    test_end_to_end()
    print("ALL TESTS PASSED")
