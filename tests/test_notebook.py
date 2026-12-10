"""Smoke-test VidiFun_Colab.ipynb: execute its cells on CPU against tiny Wan models.

Shell lines (`!pip ...`) are skipped and google.colab / IPython.display are stubbed;
everything else (embedding the engine, the form values, the Generate cell's logic,
ffmpeg finishing) runs as written.

Run:  python tests/test_notebook.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def _cells():
    nb = json.load(open(os.path.join(ROOT, "VidiFun_Colab.ipynb"), encoding="utf-8"))
    return [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]


def _stub_modules(shown: list):
    display_mod = types.ModuleType("IPython.display")
    display_mod.Video = lambda path, **kw: ("video", path, kw)
    display_mod.display = lambda obj: shown.append(obj)
    ipy = types.ModuleType("IPython")
    ipy.display = display_mod
    sys.modules["IPython"] = ipy
    sys.modules["IPython.display"] = display_mod


def test_notebook_cells():
    from test_core_tiny import _build_tiny_repo, _tiny_preset

    cells = _cells()
    assert len(cells) == 7, len(cells)
    install, write_core, detect, generate, download, gallery, free = cells

    # Install cell: valid Python once IPython shell escapes are removed.
    compile("\n".join("pass" if l.lstrip().startswith("!") else l for l in install.splitlines()), "install", "exec")
    compile(download, "download", "exec")

    shown: list = []
    _stub_modules(shown)
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        sys.path.insert(0, work)
        sys.modules.pop("vidifun_core", None)
        try:
            ns: dict = {}
            exec(compile(write_core, "write_core", "exec"), ns)
            assert open("vidifun_core.py").read() == open(os.path.join(ROOT, "vidifun_core.py")).read(), \
                "notebook embeds a stale vidifun_core.py: run tools/build_notebook.py"
            exec(compile(detect, "detect", "exec"), ns)
            vc = ns["vc"]
            assert vc.__file__ == os.path.join(work, "vidifun_core.py")
            vc.PRESETS["tiny-t2v"] = _tiny_preset(_build_tiny_repo(work, expand_timesteps=False), i2v=False)

            # Run the Generate cell as a user would, with the tiny model and finishing enabled.
            src = generate.replace('model = "auto"', 'model = "tiny-t2v"', 1)
            src = src.replace("duration_seconds = 5", "duration_seconds = 1", 1)
            src = src.replace("upscale_to_1080p = False", "upscale_to_1080p = True", 1)
            src = src.replace("double_frame_rate = False", "double_frame_rate = True", 1)
            assert src.count("tiny-t2v") == 1 and "upscale_to_1080p = True" in src
            exec(compile(src, "generate", "exec"), ns)

            assert os.path.exists(ns["result"]["path"])
            assert ns["final_path"].endswith("_enhanced_1080p_x2fps.mp4") and os.path.exists(ns["final_path"])
            assert ns["result"]["num_frames"] == 9  # 1 s * 8 fps -> 9 = 4*2+1
            assert shown and shown[-1][0] == "video" and shown[-1][1] == ns["final_path"]

            exec(compile(gallery, "gallery", "exec"), ns)
            exec(compile(free, "free", "exec"), ns)
            assert "base" not in vc._PIPE_CACHE
        finally:
            os.chdir(old_cwd)
            sys.path.remove(work)


if __name__ == "__main__":
    test_notebook_cells()
    print("NOTEBOOK TEST PASSED")
