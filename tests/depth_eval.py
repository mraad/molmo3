#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["numpy", "requests"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Dense depth vs Molmo3 points on DIODE val (dense laser ground truth). Needs server.py and the dense sidecar(s) running.

    tests/depth_eval.py [--data DIR] [--url http://127.0.0.1:8000] [--grid 6] [--out results/depth-eval]
                        [--dense moge=http://127.0.0.1:8001,pditL=http://127.0.0.1:8002,...]

Per frame, the same requests as the app's "Detect depth" (FoV, then an N×N depth grid with chunk 36), plus one dense map per
sidecar: without --dense, server.py's /api/dense_depth (named moge); with --dense, POST /depth on each sidecar directly, so
all maps share one set of Molmo3 samples. Scored on the pixels every method covers (DIODE valid ∩ every dense map valid ∩ grid
cells with a Molmo3 depth). Rows, for each dense map NAME:
- idw:              Molmo3 points + IDW, an exact port of app.js interpolateDepth (the app today)
- NAME:             the map alone (metric maps only; a "relative": true map has no units)
- NAME_s:           map × s, s = median(Molmo3 depth / map) at the Molmo3 points (one scale, no ground truth; the app today)
- NAME_ab:          a·map + b, robust (L1) fit to the Molmo3 points (no ground truth; needed for relative maps)
- NAME_oracle_s:    map × median(gt) / median(map): scale-aligned reference (uses ground truth)
- NAME_oracle_ab:   least-squares a·map + b to the ground truth: squared-error reference (uses ground truth)
`--data` holds DIODE val frames as */*/*/*_depth.npy with the .png and _depth_mask.npy beside them (any subset).
Rows are saved after each frame; a rerun skips frames already in rows.json.
"""
import argparse, base64, glob, json, math, os, statistics, time

import numpy as np
import requests
from eval_io import run_id, save

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/opt/dlami/nvme/diode")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--grid", type=int, default=6)
ap.add_argument("--model", choices=("4B", "8B"), default="8B")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "depth-eval"))
ap.add_argument("--dense", default="", help="name=url,... dense sidecars to query directly (default: moge via server.py)")
ap.add_argument("--chunk", type=int, default=36)
ap.add_argument("--replay", action="store_true", help="rescore cached predictions without contacting servers")
a = ap.parse_args()
if not 2 <= a.grid <= 32 or not 1 <= a.chunk <= 36 or a.grid ** 2 > a.chunk * 32:
    ap.error("need grid 2..32 and chunks of 1..36 points, at most 32 chunks")
DEPTH_CHUNK = a.chunk
DENSE = dict(kv.split("=", 1) for kv in a.dense.split(",")) if a.dense else {"moge": None}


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


def fit_affine(m, d, iters=30):
    """Robust (L1, by IRLS) a, b with a·m + b ≈ d; None with fewer than 3 points or a fit that is not increasing."""
    if len(m) < 3:
        return None
    A = np.stack([m, np.ones_like(m)], 1)
    x = np.linalg.lstsq(A, d, rcond=None)[0]
    eps = 1e-3 * max(float(np.median(np.abs(d))), 1e-6)
    for _ in range(iters):
        w = 1 / np.maximum(np.abs(A @ x - d), eps)
        x = np.linalg.lstsq(A * w[:, None] ** 0.5, d * w ** 0.5, rcond=None)[0]
    return (float(x[0]), float(x[1])) if x[0] > 0 else None


# Self-check: the L1 fit ignores a gross outlier that pulls least squares off.
_m = np.arange(1.0, 11.0)
_d = 2 * _m + 1
_d[3] = 50
_ab = fit_affine(_m, _d)
assert _ab is not None and np.allclose(_ab, (2, 1), atol=1e-2) and fit_affine(_m[:2], _d[:2]) is None


def metrics(p, g):
    p = np.maximum(p, 1e-3)  # an affine fit can go <= 0 on a few pixels; keep the ratio test meaningful
    r = np.maximum(p / g, g / p)
    return {"abs_rel": float(np.mean(np.abs(p - g) / g)), "delta1": float(np.mean(r < 1.25)), "scale": float(np.median(p) / np.median(g))}


def generate(png, prompt, **form):
    r = requests.post(f"{a.url}/api/generate", files=[("image", ("f.png", png, "image/png"))],
                      data={"prompt": prompt, "model": a.model, **form}, timeout=900)
    r.raise_for_status()
    return r.json()


def predict(path):
    png = open(path.replace("_depth.npy", ".png"), "rb").read()
    t0 = time.time()
    fov = next((e["coordinates"][0] for e in generate(png, "Give the horizontal and vertical field of view of this image, in degrees.",
                max_new_tokens=64).get("multi_modal", []) if e["type"] == "camera_intrinsics"), None)
    n = a.grid
    grid = [{"x_norm": (i + 0.5) / n, "y_norm": (j + 0.5) / n} for j in range(n) for i in range(n)]
    per = math.ceil(len(grid) / math.ceil(len(grid) / DEPTH_CHUNK))
    doc = generate(png, "What is the depth of {points}?", points=json.dumps(grid), max_new_tokens=64 + per * 24,
                   chunk=DEPTH_CHUNK, **({"hfov": fov["hfov"], "vfov": fov["vfov"]} if fov else {}))
    pts = [c for e in doc.get("multi_modal", []) if e["type"] == "points_3d" for c in e["coordinates"]
           if 0 < c.get("depth", 0) < math.inf and 0 <= c["x_norm"] <= 1 and 0 <= c["y_norm"] <= 1]
    t1 = time.time()
    row = {"frame": os.path.basename(path), "scene": "indoor" if "/indoors/" in path else "outdoor", "molmo_points": len(pts),
           "grid": n * n, "molmo_hfov": fov and fov["hfov"], "gt_hfov": 60.0, "molmo_s": round(t1 - t0, 2)}
    raw = {}
    for name, url in DENSE.items():
        t = time.time()
        dd = (requests.post(f"{url}/depth", data=png, headers={"Content-Type": "application/octet-stream"}, timeout=300)
              if url else requests.post(f"{a.url}/api/dense_depth", files={"image": ("f.png", png, "image/png")}, timeout=300))
        dd.raise_for_status()
        dd = dd.json()
        if "error" in dd:
            raise RuntimeError(dd["error"])
        raw[name] = dd
        row[f"{name}_hfov"], row[f"{name}_seconds"] = dd.get("hfov"), round(time.time() - t, 3)
    return row, pts, raw


def frame(path):
    cache = os.path.join(cache_dir, os.path.basename(path) + ".json")
    if a.replay:
        with open(cache) as f:
            row, pts, raw = json.load(f)
    else:
        row, pts, raw = predict(path)
        save(cache, (row, pts, raw))
    maps = {}
    for name, dd in raw.items():
        maps[name] = (np.frombuffer(base64.b64decode(dd["depth"]), np.float16).reshape(dd["h"], dd["w"]).astype(np.float32),
                      bool(dd.get("relative")))
    gt = np.load(path).squeeze().astype(np.float32)
    gmask = (np.load(path.replace("_depth.npy", "_depth_mask.npy")) > 0) & (gt > 0)
    H, W = gt.shape
    n = a.grid
    if not pts:
        return row
    su, sv, sd = (np.array([c[k] for c in pts], dtype=np.float64) for k in ("x_norm", "y_norm", "depth"))
    # Molmo3 points against the ground truth at their pixels (nearest), and each metric map at the same points.
    px, py = np.minimum((su * W).astype(int), W - 1), np.minimum((sv * H).astype(int), H - 1)
    ok = gmask[py, px]
    if ok.any():
        row["molmo_points_abs_rel"] = float(np.median(np.abs(sd[ok] - gt[py, px][ok]) / gt[py, px][ok]))
    fits = {}  # name -> (s, (a, b) or None), fitted to the Molmo3 points only
    for name, (dmap, rel) in maps.items():
        mo, mok = bilinear(dmap, su, sv)
        if (ok & mok).any() and not rel:
            row[f"{name}_points_abs_rel"] = float(np.median(np.abs(mo[ok & mok] - gt[py, px][ok & mok]) / gt[py, px][ok & mok]))
        if mok.any():
            fits[name] = (float(np.median(sd[mok] / mo[mok])), fit_affine(mo[mok], sd[mok]))
            row[f"{name}_fit"] = fits[name]
    # Pixels every method covers.
    ys, xs = np.mgrid[0:H, 0:W]
    us, vs = ((xs + 0.5) / W).ravel(), ((ys + 0.5) / H).ravel()
    cells = np.zeros(n * n, bool)
    cells[np.minimum((sv * n).astype(int), n - 1) * n + np.minimum((su * n).astype(int), n - 1)] = True
    in_cell = cells[np.minimum((vs * n).astype(int), n - 1) * n + np.minimum((us * n).astype(int), n - 1)]
    dense = {name: bilinear(dmap, us, vs) for name, (dmap, _) in maps.items()}
    common = gmask.ravel() & in_cell
    for name, (_, valid) in dense.items():
        common &= valid
        row[f"{name}_coverage"] = float((gmask.ravel() & valid).sum() / gmask.sum())
    row["pixels"] = int(common.sum())
    if len(fits) < len(maps) or row["pixels"] < 100:
        return row
    g = gt.ravel()[common]
    pred = {"idw": np.concatenate([idw(us[common][k:k + 50000], vs[common][k:k + 50000], su, sv, sd)
                                   for k in range(0, len(g), 50000)])}
    for name, (dvals, _) in dense.items():
        m, (s, ab) = dvals[common], fits[name]
        if not maps[name][1]:
            pred[name] = m
            pred[f"{name}_guard"] = m * s if .5 <= s <= 2 else m
            # Large or inconsistent log-ratios reduce the correction toward the metric prior.
            mo, ok = bilinear(maps[name][0], su, sv)
            logs = np.log(sd[ok] / mo[ok])
            center = np.median(logs)
            mad = np.median(np.abs(logs - center))
            keep = np.abs(logs - center) <= max(.05, 3 * 1.4826 * mad)
            correction = np.median(logs[keep])
            confidence = min(1, keep.sum() / 6) / (1 + (mad / .2)**2 + (correction / math.log(2))**4)
            pred[f"{name}_robust"] = m * np.exp(correction)
            pred[f"{name}_weighted"] = m * np.exp(confidence * correction)
        pred[f"{name}_s"] = m * s
        pred[f"{name}_ab"] = m * ab[0] + ab[1] if ab else m * s  # no increasing fit: fall back to the scale
        pred[f"{name}_oracle_s"] = m * np.median(g) / np.median(m)
        oa = np.linalg.lstsq(np.stack([m, np.ones_like(m)], 1), g, rcond=None)[0]
        pred[f"{name}_oracle_ab"] = m * oa[0] + oa[1]
    for k, p in pred.items():
        row[k] = metrics(p, g)
    return row


def methods(rows):
    """Scored method names in first-seen order (rows hold a metrics dict under each)."""
    return list(dict.fromkeys(k for r in rows for k, v in r.items() if isinstance(v, dict) and "abs_rel" in v))


def summary(rows):
    out = {}
    for scene in ("indoor", "outdoor", "all"):
        attempted = [r for r in rows if scene in ("all", r["scene"])]
        if not attempted:
            continue
        grp = [r for r in attempted if "idw" in r]
        s: dict = {"n": len(grp), "frames_without_score": len(attempted) - len(grp)}
        for k in methods(grp):
            s[k] = {m: round(statistics.mean(r[k][m] for r in grp), 3) for m in ("abs_rel", "delta1")}
            s[k]["fail_rate"] = round(sum(r[k]["delta1"] < 0.5 for r in grp) / len(grp), 3)  # arXiv 2611.20518: fail = δ1 < 0.5
            s[k]["median_abs_log_scale"] = round(statistics.median(abs(math.log(r[k]["scale"])) for r in grp), 3)
        for k in dict.fromkeys(k for r in grp for k in r if k.endswith("_points_abs_rel")):
            v = [r[k] for r in grp if k in r]
            s[k + "_median"] = round(statistics.median(v), 3) if v else None
        s["molmo_point_coverage"] = round(statistics.mean(r["molmo_points"] / r["grid"] for r in attempted), 3)
        s["molmo_seconds_mean"] = round(statistics.mean(r["molmo_s"] for r in attempted), 2)
        for name in DENSE:
            v = [r[f"{name}_seconds"] for r in attempted if f"{name}_seconds" in r]
            s[f"{name}_seconds_mean"] = round(statistics.mean(v), 3) if v else None
        groups = sorted({r["frame"].split("_")[0] for r in grp})
        s["scene_balanced"] = {k: {m: round(statistics.mean(
            statistics.mean(r[k][m] for r in grp if r["frame"].split("_")[0] == group)
            for group in groups), 4) for m in ("delta1", "abs_rel")} for k in methods(grp)}
        for key in ("molmo_hfov", *(name + "_hfov" for name in DENSE)):
            errors = [abs(r[key] - r["gt_hfov"]) for r in attempted if r.get(key)]
            if errors:
                s[key + "_median_error"] = round(statistics.median(errors), 3)
        out[scene] = s
    return out


os.makedirs(a.out, exist_ok=True)
tag = run_id(a)
rows_path = os.path.join(a.out, f"rows-{tag}.json")
cache_dir = os.path.join(a.out, "predictions", tag)
os.makedirs(cache_dir, exist_ok=True)
rows = json.load(open(rows_path)) if not a.replay and os.path.exists(rows_path) else []
done = {r["frame"] for r in rows}
paths = sorted(glob.glob(os.path.join(a.data, "*/*/*/*/*_depth.npy")) or glob.glob(os.path.join(a.data, "*/*/*/*_depth.npy")))
assert paths, f"no DIODE frames under {a.data}"
for i, p in enumerate(paths):
    if os.path.basename(p) in done:
        continue
    r = frame(p)
    rows.append(r)
    if not a.replay:
        save(rows_path, rows)
    sc = " ".join(f"{k} {r[k]['delta1']:.2f}" for k in methods([r]))
    print(f"{i + 1:3d}/{len(paths)} {r['scene']:7s} pts {r['molmo_points']:2d}/{r['grid']} {r['molmo_s']:5.1f}s  δ1: {sc}", flush=True)
s = summary(rows)
if a.replay:
    save(rows_path, rows)
save(os.path.join(a.out, f"summary-{tag}.json"), s)
print(json.dumps(s, indent=1))
