#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.11.*", "torchvision", "transformers==5.5.3", "numpy", "pillow"]
# [tool.uv]
# exclude-newer = "2026-04-12T00:00:00Z"
# ///
"""Depth grid on 1 and on G GPUs: one request, chunks batched on one GPU, and chunks spread over G GPUs.

    tests/bench_depth.py test-images/sk_coffee.png [--model 8B] [--n 8] [--gpus 4]

Needs no server: it loads one model copy per GPU (17 GB each for 8B). Results: docs/index.html, 7.4.

Each GPU process holds its own model copy. A barrier starts the multi-GPU runs together; the wall time
of a multi-GPU run is the slowest GPU.
"""
import argparse, time
import multiprocessing as mp
import numpy as np

MODELS = {"8B": ("allenai/Molmo3-8B", "c142d44cd6a01715a847701b4e6c6c40a5476590"),
          "4B": ("allenai/Molmo3-4B", "59552be9728184f8ed4a852100119619032ee864")}


def split(xs, k):
    return [xs[i * len(xs) // k:(i + 1) * len(xs) // k] for i in range(k)]


def worker(gpu, a, plan, barrier, out):
    """Runs the steps in `plan` on one GPU: (name, k, chunk indices, sync?): the grid split into k chunks, this
    GPU batches the chunks at those indices. Puts (name, gpu, secs, depths)."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = f"cuda:{gpu}"
    repo, rev = MODELS[a.model]
    proc = AutoProcessor.from_pretrained(repo, revision=rev, trust_remote_code=True, max_crops=8)
    net = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    img = Image.open(a.image).convert("RGB")
    n = a.n

    def run(chunks):
        msgs = []
        for pts in chunks:
            tag, g = proc.encode_document({"type": "points", "coordinates": pts}, images=[img])
            msgs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"What is the depth of {tag}?"}],
                          "grounding": g}])
        torch.cuda.synchronize(dev); t = time.time()
        inputs = proc.apply_chat_template(msgs, tokenize=True, images=[img] * len(chunks)).to(dev)
        with torch.inference_mode():
            o = net.generate(**inputs, max_new_tokens=64 + 24 * max(map(len, chunks)), do_sample=False, return_dict_in_generate=True)
        depths, L = {}, inputs["input_ids"].shape[1]
        for b in range(len(chunks)):
            doc = proc.decode_text(proc.decode(o.sequences[b, L:], mode="string"), o.grounding[b], images=[img])
            for el in doc["multi_modal"]:
                for c in el.get("coordinates", []):
                    if "depth" in c:  # snap to the grid cell: points come back sorted, not in input order
                        depths[(min(n - 1, int(c["x_norm"] * n)), min(n - 1, int(c["y_norm"] * n)))] = c["depth"]
        torch.cuda.synchronize(dev)
        return depths, time.time() - t

    grid = [{"mm_ix": 0, "time": 0.0, "x_norm": (i + .5) / n, "y_norm": (j + .5) / n} for j in range(n) for i in range(n)]
    run([grid[:4]])  # warm-up
    for name, k, idx, sync in plan:
        if sync:
            barrier.wait()
        chunks = split(grid, k)
        d, s = run([chunks[i] for i in idx])
        out.put((name, gpu, s, d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--model", default="8B")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--gpus", type=int, default=4)
    a = ap.parse_args()
    G = a.gpus
    ctx = mp.get_context("spawn")
    barrier, out = ctx.Barrier(G), ctx.Queue()
    # Steps: one-GPU steps run on GPU 0 only; multi-GPU steps give GPU g its share of the chunks.
    one = [("1 GPU, 1 request", 1, [0], False),
           ("1 GPU, 4 chunks batched", 4, range(4), False),
           ("1 GPU, 8 chunks batched", 8, range(8), False)]
    multi = lambda i: [(f"{G} GPUs, {G} chunks (1 per GPU)", G, [i], True),
                       (f"{G} GPUs, {2 * G} chunks (2 batched per GPU)", 2 * G, [2 * i, 2 * i + 1], True)]
    plans = [[(*x[:2], list(x[2]), x[3]) for x in (one if g == 0 else []) + multi(g)] for g in range(G)]
    # The one-GPU steps on GPU 0 come before the barrier, so the others wait there; that does not touch their timings.
    procs = [ctx.Process(target=worker, args=(g, a, plans[g], barrier, out)) for g in range(G)]
    for p in procs:
        p.start()
    res = {}
    for _ in range(sum(map(len, plans))):
        name, g, s, d = out.get()
        r = res.setdefault(name, {"secs": 0.0, "d": {}})
        r["secs"] = max(r["secs"], s); r["d"].update(d)
    for p in procs:
        p.join()
    names = [x[0] for x in one] + [x[0] for x in multi(0)]
    base = res[names[0]]
    print(f"{a.model} {a.n}x{a.n} = {a.n ** 2} points")
    for nm in names:
        r = res[nm]
        common = [k for k in r["d"] if k in base["d"]]
        rel = np.array([abs(r["d"][k] - base["d"][k]) / base["d"][k] for k in common])
        print(f"  {nm:34s} {r['secs']:6.1f}s  x{base['secs'] / r['secs']:4.1f}  {len(r['d']):3d} points  "
              f"vs 1 request: median {np.median(rel):.3f}, max {rel.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
