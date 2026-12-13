#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["numpy", "requests", "pillow", "matplotlib"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Experiment: does Molmo3 answer point depth better when it also gets the MoGe-3 depth map as a second image?

    tests/depth_input_eval.py [--data DIR] [--url http://127.0.0.1:8000] [--grid 6] [--out results/depth-input-eval]

This is a workaround test, not Molmo3's depth-input channel: the released weights have no such layer (docs/LITERATURE.md 5).
Molmo3 was not trained to read a depth picture. Needs server.py and moge_server.py running, and DIODE val (see depth_eval.py).
Per frame, the same N×N points are asked three times: the image alone (`rgb`), and the image plus the MoGe map drawn as
a `gray` or a `turbo` picture, with the near and far distance stated in the prompt. Scored at the points every method
answers and the laser covers: `rgb`, `gray`, `turbo`, `moge` (MoGe at the points) and `moge_s` (MoGe × s, s from `rgb`).
`follow` = median |answer − MoGe| / MoGe: near 0 means Molmo3 copies the map. Rows are saved per frame; a rerun resumes.
"""
import argparse, base64, glob, io, json, math, os, statistics

import numpy as np
import requests
from eval_io import run_id, save
from matplotlib import colormaps
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/opt/dlami/nvme/diode")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--grid", type=int, default=6)
ap.add_argument("--model", choices=("4B", "8B"), default="8B")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "depth-input-eval"))
a = ap.parse_args()
if not 2 <= a.grid <= 32:
    ap.error("grid must be 2..32")
PROMPT = "What is the depth of {points}?"
LEGEND = {"gray": "white is {near:.1f} m and black is {far:.1f} m", "turbo": "dark blue is {near:.1f} m and dark red is {far:.1f} m"}
METHODS = ("rgb", "gray", "turbo", "moge", "moge_s")


def picture(dmap, kind):
    """MoGe map (0 = no depth) as a PNG on a log scale between the 2nd and 98th percentile; no depth is drawn as far."""
    valid = dmap > 0
    near, far = (float(v) for v in np.percentile(dmap[valid], [2, 98]))
    t = np.where(valid, (np.log(np.clip(dmap, near, far)) - math.log(near)) / max(math.log(far / near), 1e-6), 1.0)
    rgb = np.repeat((1 - t)[..., None], 3, -1) if kind == "gray" else colormaps["turbo"](t)[..., :3]
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue(), near, far


def ask(pngs, prompt, grid):
    r = requests.post(f"{a.url}/api/generate", files=[("image", (f"{i}.png", p, "image/png")) for i, p in enumerate(pngs)],
                      data={"prompt": prompt, "model": a.model, "points": json.dumps(grid), "chunk": 36, "max_new_tokens": 64 + min(len(grid), 36) * 24},
                      timeout=900)
    r.raise_for_status()
    # Answers come back sorted by position, so match each to its grid cell.
    n, out = a.grid, {}
    for e in r.json().get("multi_modal", []):
        for c in e["coordinates"] if e["type"] == "points_3d" else []:
            if c.get("depth", 0) > 0 and c.get("mm_ix", 0) == 0:
                out[min(int(c["y_norm"] * n), n - 1) * n + min(int(c["x_norm"] * n), n - 1)] = c["depth"]
    return out


def score(p, g):
    return {"delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)), "abs_rel": float(np.median(np.abs(p - g) / g))}


def frame(path):
    gt = np.load(path).squeeze().astype(np.float32)
    gmask = (np.load(path.replace("_depth.npy", "_depth_mask.npy")) > 0) & (gt > 0)
    png = open(path.replace("_depth.npy", ".png"), "rb").read()
    dd = requests.post(f"{a.url}/api/dense_depth", files={"image": ("f.png", png, "image/png")}, timeout=300)
    dd.raise_for_status()
    dd = dd.json()
    if dd.get("relative") or "error" in dd:
        raise RuntimeError(dd.get("error", "expected a metric depth map"))
    dmap = np.frombuffer(base64.b64decode(dd["depth"]), np.float16).reshape(dd["h"], dd["w"]).astype(np.float32)
    n = a.grid
    grid = [{"x_norm": (i + 0.5) / n, "y_norm": (j + 0.5) / n} for j in range(n) for i in range(n)]
    row = {"frame": os.path.basename(path), "scene": "indoor" if "/indoors/" in path else "outdoor"}
    ans = {"rgb": ask([png], PROMPT, grid)}
    for kind in ("gray", "turbo"):
        if not (dmap > 0).any():  # MoGe found no depth: nothing to draw, so the frame cannot be scored
            ans[kind] = {}
            continue
        pic, near, far = picture(dmap, kind)
        ans[kind] = ask([png, pic], f"Image 2 is a depth map of Image 1: {LEGEND[kind].format(near=near, far=far)}, on a log scale. "
                        + PROMPT, grid)
    row["answered"] = {k: len(v) for k, v in ans.items()}
    # Ground truth and MoGe at each grid point (nearest pixel), then the cells every method covers.
    cell = lambda m, k: m[min(int((k // n + 0.5) / n * m.shape[0]), m.shape[0] - 1), min(int((k % n + 0.5) / n * m.shape[1]), m.shape[1] - 1)]
    # Fit before intersecting with laser coverage or the other prompting conditions.
    ratios = [d / cell(dmap, k) for k, d in ans["rgb"].items() if cell(dmap, k) > 0]
    ks = [k for k in range(n * n) if cell(gmask, k) and cell(dmap, k) > 0 and all(k in v for v in ans.values())]
    row["points"] = len(ks)
    if len(ks) < 5:
        return row
    g, m = np.array([cell(gt, k) for k in ks], float), np.array([cell(dmap, k) for k in ks], float)
    pred = {k: np.array([v[i] for i in ks], float) for k, v in ans.items()}
    pred.update(moge=m, moge_s=m * np.median(ratios))
    for k in METHODS:
        row[k] = score(pred[k], g)
    row["follow"] = {k: float(np.median(np.abs(pred[k] - m) / m)) for k in ("rgb", "gray", "turbo")}
    return row


def summary(rows):
    out = {}
    for scene in ("indoor", "outdoor", "all"):
        grp = [r for r in rows if "rgb" in r and scene in ("all", r["scene"])]
        if grp:
            out[scene] = {"n": len(grp), **{k: {m: round(statistics.mean(r[k][m] for r in grp), 3) for m in ("delta1", "abs_rel")} for k in METHODS},
                          "follow": {k: round(statistics.median(r["follow"][k] for r in grp), 3) for k in ("rgb", "gray", "turbo")},
                          # over every attempted frame, so frames a condition did not answer count against it
                          "answered": {k: round(statistics.mean(r["answered"][k] for r in rows if scene in ("all", r["scene"])) / a.grid ** 2, 3)
                                       for k in ("rgb", "gray", "turbo")},
                          "unscored_frames": [r["frame"] for r in rows if "rgb" not in r and scene in ("all", r["scene"])]}
    return out


# Self-check: the picture is white at the near end and black at the far end, and "no depth" is drawn as far.
_p = np.array(Image.open(io.BytesIO(picture(np.array([[1., 10.], [100., 0.]], np.float32), "gray")[0])))
assert _p[0, 0, 0] > 250 and _p[1, 0, 0] < 5 and _p[1, 1, 0] < 5 and 100 < _p[0, 1, 0] < 160, _p[..., 0]
assert score(np.array([1., 2.]), np.array([1., 1.])) == {"delta1": 0.5, "abs_rel": 0.5}

os.makedirs(a.out, exist_ok=True)
tag = run_id(a)
rows_path = os.path.join(a.out, f"rows-{tag}.json")
rows = json.load(open(rows_path)) if os.path.exists(rows_path) else []
done = {r["frame"] for r in rows}
paths = sorted(glob.glob(os.path.join(a.data, "*/*/*/*/*_depth.npy")) or glob.glob(os.path.join(a.data, "*/*/*/*_depth.npy")))
assert paths, f"no DIODE frames under {a.data}"
for i, p in enumerate(paths):
    if os.path.basename(p) in done:
        continue
    r = frame(p)
    rows.append(r)
    save(rows_path, rows)
    print(f"{i + 1:3d}/{len(paths)} {r['scene']:7s} pts {r['points']:2d}  δ1: " + " ".join(f"{k} {r[k]['delta1']:.2f}" for k in METHODS if k in r), flush=True)
s = summary(rows)
save(os.path.join(a.out, f"summary-{tag}.json"), s)
print(json.dumps(s, indent=1))
