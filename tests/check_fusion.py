# /// script
# dependencies = ["numpy", "requests", "pillow", "matplotlib"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Exercise both evaluators without GPUs, including checkpoint isolation and offline replay."""
import base64
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

here = Path(__file__).parent


def respond(url, **kwargs):
    if url.endswith(("dense_depth", "/depth")):
        raw = np.ones((16, 16), np.float16).tobytes()
        answer = dict(depth=base64.b64encode(raw).decode(), w=16, h=16, hfov=58)
    else:
        grid = json.loads(kwargs["data"].get("points", "[]"))
        points = [dict(p, depth=1 if i < 5 else 3) for i, p in enumerate(grid)]
        if len(kwargs["files"]) > 1:
            points = points[3:]
        answer = {"multi_modal": [{"type": "points_3d", "coordinates": points}]}
    return Mock(json=lambda: answer)


with TemporaryDirectory() as tmp:
    folder = Path(tmp) / "indoors/scene/scan"
    folder.mkdir(parents=True)
    np.save(folder / "001_depth.npy", np.ones((16, 16)))
    np.save(folder / "001_depth_mask.npy", np.ones((16, 16)))
    (folder / "001.png").write_bytes(b"test")

    def run(script, *flags):
        args = [script, "--data", tmp, "--out", tmp, "--grid", "3", *flags]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(str(here / script))

    with patch("requests.post", side_effect=respond) as post:
        first = run("depth_eval.py")
        missed = dict(scene="indoor", molmo_points=0, grid=9, molmo_s=1)
        stats = first["summary"](first["rows"] + [missed])["all"]
        assert stats["frames_without_score"] == 1 and stats["molmo_point_coverage"] == .5
        assert first["rows"][0]["moge_s"]["abs_rel"] == 0
        assert first["s"]["all"]["scene_balanced"]["moge_robust"]["delta1"] == 1
        assert run("depth_eval.py", "--model", "4B")["tag"] != first["tag"]
        assert run("depth_eval.py", "--dense", "other=http://other")["tag"] != first["tag"]
        # Six common points have median 3, but the nine available RGB depths have median 1.
        assert run("depth_input_eval.py")["rows"][0]["moge_s"]["abs_rel"] == 0
        post.reset_mock()
        assert run("depth_eval.py", "--replay")["s"] == run("depth_eval.py")["s"]
        post.assert_not_called()
print("Fusion checks passed")
