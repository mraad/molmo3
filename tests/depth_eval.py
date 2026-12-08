#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["numpy", "requests"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Dense depth vs Molmo3 points on DIODE val (dense laser ground truth). Needs server.py and moge_server.py running.

    tests/depth_eval.py [--data DIR] [--url http://127.0.0.1:8000] [--grid 6] [--out results/depth-eval]

Per frame, the same requests as the app's "Detect depth" (FoV, then an N×N depth grid with chunk 36), plus /api/dense_depth.
Scored on the pixels every method covers (DIODE valid ∩ MoGe valid ∩ grid cells with a Molmo3 depth):
- idw:     Molmo3 points + IDW, an exact port of app.js interpolateDepth (the app today)
- moge:    MoGe-3 L metric depth alone
- moge_s:  MoGe-3 L × s, s = median(Molmo3 depth / MoGe depth) at the Molmo3 points (one scale, no ground truth)
- oracle:  MoGe-3 L × median(gt) / median(MoGe): the best any single scale can do (uses ground truth)
`--data` holds DIODE val frames as */*/*/*_depth.npy with the .png and _depth_mask.npy beside them (any subset).
Rows are saved after each frame; a rerun skips frames already in rows.json.
"""
import argparse, base64, glob, json, math, os, statistics, time

import numpy as np
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/opt/dlami/nvme/diode")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--grid", type=int, default=6)
ap.add_argument("--model", default="8B")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "depth-eval"))
a = ap.parse_args()
DEPTH_CHUNK, METHODS = 36, ("idw", "moge", "moge_s", "oracle")


def idw(us, vs, su, sv, sd):
    """app.js interpolateDepth over arrays of (u, v): weights 1 / dist^4 over every sample, exact hit = its depth."""
    q = (su[None, :] - us[:, None]) ** 2 + (sv[None, :] - vs[:, None]) ** 2
    hit = q < 1e-9
    w = 1 / np.maximum(q, 1e-9) ** 2
    out = (w * sd).sum(1) / w.sum(1)
    rows, cols = np.nonzero(hit)
    out[rows] = sd[cols]
    return out


def bilinear(m, us, vs):
    """Sample map m (h, w; 0 = no depth) at normalized (u, v), pixel centres; valid only if all four corners are."""
    h, w = m.shape
    x, y = np.clip(us * w - 0.5, 0, w - 1), np.clip(vs * h - 0.5, 0, h - 1)
    x0, y0 = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    fx, fy = x - x0, y - y0
    c = [m[y0, x0], m[y0, x0 + 1], m[y0 + 1, x0], m[y0 + 1, x0 + 1]]
    val = (c[0] * (1 - fx) + c[1] * fx) * (1 - fy) + (c[2] * (1 - fx) + c[3] * fx) * fy
    return val, np.all([ci > 0 for ci in c], axis=0)


# Self-checks: IDW against values from app.js interpolateDepth in node; bilinear on a ramp.
_s = (np.array([.25, .75, .5]), np.array([.25, .25, .75]), np.array([1., 2., 3.]))
assert np.allclose(idw(np.array([.4, .9, .75]), np.array([.5, .9, .25]), *_s), [2.1448583815203657, 2.784758366621191, 2])
assert np.isclose(bilinear(np.array([[1., 2.], [1., 2.]]), np.array([.5]), np.array([.5]))[0][0], 1.5)


def metrics(p, g):
    r = np.maximum(p / g, g / p)
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)), "delta1": float(np.mean(r < 1.25)), "scale": float(np.median(p) / np.median(g))}


def generate(png, prompt, **form):
    r = requests.post(f"{a.url}/api/generate", files=[("image", ("f.png", png, "image/png"))],
                      data={"prompt": prompt, "model": a.model, **form}, timeout=900)
    r.raise_for_status()
    return r.json()


def frame(path):
    gt = np.load(path).squeeze().astype(np.float32)
    gmask = (np.load(path.replace("_depth.npy", "_depth_mask.npy")) > 0) & (gt > 0)
    png = open(path.replace("_depth.npy", ".png"), "rb").read()
    H, W = gt.shape
    t0 = time.time()
    fov = next((e["coordinates"][0] for e in generate(png, "Give the horizontal and vertical field of view of this image, in degrees.",
                max_new_tokens=64).get("multi_modal", []) if e["type"] == "camera_intrinsics"), None)
    n = a.grid
    grid = [{"x_norm": (i + 0.5) / n, "y_norm": (j + 0.5) / n} for j in range(n) for i in range(n)]
    per = math.ceil(len(grid) / math.ceil(len(grid) / DEPTH_CHUNK))
    doc = generate(png, "What is the depth of {points}?", points=json.dumps(grid), max_new_tokens=64 + per * 24,
                   chunk=DEPTH_CHUNK, **({"hfov": fov["hfov"], "vfov": fov["vfov"]} if fov else {}))
    pts = [c for e in doc.get("multi_modal", []) if e["type"] == "points_3d" for c in e["coordinates"]
           if c.get("depth", 0) > 0 and math.isfinite(c["x_norm"]) and math.isfinite(c["y_norm"])]
    t1 = time.time()
    dd = requests.post(f"{a.url}/api/dense_depth", files={"image": ("f.png", png, "image/png")}, timeout=300)
    dd.raise_for_status()
    dd = dd.json()
    dmap = np.frombuffer(base64.b64decode(dd["depth"]), np.float16).reshape(dd["h"], dd["w"]).astype(np.float32)
    t2 = time.time()
    row = {"frame": os.path.basename(path), "scene": "indoor" if "/indoors/" in path else "outdoor", "molmo_points": len(pts),
           "grid": n * n, "molmo_hfov": fov and fov["hfov"], "moge_hfov": dd["hfov"], "gt_hfov": 60.0,
           "molmo_s": round(t1 - t0, 2), "moge_s_time": round(t2 - t1, 3)}
    if not pts:
        return row
    su, sv, sd = (np.array([c[k] for c in pts], dtype=np.float64) for k in ("x_norm", "y_norm", "depth"))
    # Molmo3 points against the ground truth at their pixels (nearest), and MoGe at the same points.
    px, py = np.minimum((su * W).astype(int), W - 1), np.minimum((sv * H).astype(int), H - 1)
    ok = gmask[py, px]
    mo, mok = bilinear(dmap, su, sv)
    if ok.any():
        row["molmo_points_abs_rel"] = float(np.median(np.abs(sd[ok] - gt[py, px][ok]) / gt[py, px][ok]))
    if (ok & mok).any():
        row["moge_points_abs_rel"] = float(np.median(np.abs(mo[ok & mok] - gt[py, px][ok & mok]) / gt[py, px][ok & mok]))
    s = float(np.median(sd[mok] / mo[mok])) if mok.any() else None
    row["fit_scale"] = s
    # Pixels every method covers.
    ys, xs = np.mgrid[0:H, 0:W]
    us, vs = ((xs + 0.5) / W).ravel(), ((ys + 0.5) / H).ravel()
    cells = np.zeros(n * n, bool)
    cells[np.minimum((sv * n).astype(int), n - 1) * n + np.minimum((su * n).astype(int), n - 1)] = True
    in_cell = cells[np.minimum((vs * n).astype(int), n - 1) * n + np.minimum((us * n).astype(int), n - 1)]
    moge, mvalid = bilinear(dmap, us, vs)
    common = gmask.ravel() & mvalid & in_cell
    row["pixels"] = int(common.sum())
    row["moge_coverage"] = float((gmask.ravel() & mvalid).sum() / gmask.sum())
    if s is None or row["pixels"] < 100:
        return row
    g, m = gt.ravel()[common], moge[common]
    pred = {"idw": np.concatenate([idw(us[common][k:k + 50000], vs[common][k:k + 50000], su, sv, sd)
                                   for k in range(0, len(g), 50000)]),
            "moge": m, "moge_s": m * s, "oracle": m * np.median(g) / np.median(m)}
    for k, p in pred.items():
        row[k] = metrics(p, g)
    return row


def summary(rows):
    out = {}
    for scene in ("indoor", "outdoor", "all"):
        grp = [r for r in rows if "idw" in r and scene in ("all", r["scene"])]
        if not grp:
            continue
        s: dict = {"n": len(grp), "frames_without_score": sum(1 for r in rows if "idw" not in r and scene in ("all", r["scene"]))}
        for k in METHODS:
            s[k] = {m: round(statistics.mean(r[k][m] for r in grp), 3) for m in ("abs_rel", "delta1")}
            s[k]["fail_rate"] = round(sum(r[k]["delta1"] < 0.5 for r in grp) / len(grp), 3)  # arXiv 2611.20518: fail = δ1 < 0.5
            s[k]["median_abs_log_scale"] = round(statistics.median(abs(math.log(r[k]["scale"])) for r in grp), 3)
        for k in ("molmo_points_abs_rel", "moge_points_abs_rel"):
            v = [r[k] for r in grp if k in r]
            s[k + "_median"] = round(statistics.median(v), 3) if v else None
        s["molmo_point_coverage"] = round(statistics.mean(r["molmo_points"] / r["grid"] for r in grp), 3)
        s["molmo_seconds_mean"] = round(statistics.mean(r["molmo_s"] for r in grp), 2)
        out[scene] = s
    return out


os.makedirs(a.out, exist_ok=True)
rows_path = os.path.join(a.out, f"rows-grid{a.grid}.json")
rows = json.load(open(rows_path)) if os.path.exists(rows_path) else []
done = {r["frame"] for r in rows}
paths = sorted(glob.glob(os.path.join(a.data, "*/*/*/*/*_depth.npy")) or glob.glob(os.path.join(a.data, "*/*/*/*_depth.npy")))
assert paths, f"no DIODE frames under {a.data}"
for i, p in enumerate(paths):
    if os.path.basename(p) in done:
        continue
    r = frame(p)
    rows.append(r)
    json.dump(rows, open(rows_path, "w"), indent=1)
    sc = " ".join(f"{k} {r[k]['delta1']:.2f}" for k in METHODS if k in r)
    print(f"{i + 1:3d}/{len(paths)} {r['scene']:7s} pts {r['molmo_points']:2d}/{r['grid']} {r['molmo_s']:5.1f}s  δ1: {sc}", flush=True)
s = summary(rows)
json.dump(s, open(os.path.join(a.out, f"summary-grid{a.grid}.json"), "w"), indent=1)
print(json.dumps(s, indent=1))
