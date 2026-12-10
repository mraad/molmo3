#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.14.1", "torchvision", "numpy", "pillow", "fastapi", "uvicorn",
#   # PointDiT's requirements.txt: importing its main.py (for the exact CLI defaults) imports all of them
#   "accelerate>=1.0.0", "einops>=0.8.0", "imageio>=2.31.0", "matplotlib>=3.9.0", "opencv-python>=4.11.0.86",
#   "pyyaml>=6.0", "scipy>=1.11.0", "tensorboard>=2.15.0", "termcolor>=2.4.0", "torchmetrics>=1.4.0",
#   "tqdm>=4.66.0", "trimesh>=4.0.0", "wandb>=0.17.0",
# ]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Dense relative depth sidecar for the Molmo3 app: PointDiT (DINOv3 image encoder) behind the moge_server.py contract.

    ./pointdit_server.py [--variant L|H] [--port 8002]
    ./pointdit_server.py --variant L --check PLY IMAGE   # self-check against a PointDiT demo point cloud, then exit

Its own process for the same reason as moge_server.py (server.py's pins must not move). PointDiT is loaded read-only from a
sibling checkout (`POINTDIT_DIR`, default ../pointdit, branch fix/wild-images-exif of github.com/mraad/pointdit) with the released checkpoint in
its pretrained/ and the gated DINOv3 weights in pretrained/dinov3/ (or `DINOV3_WEIGHTS_DIR`). Linux + NVIDIA only.

POST /depth: body = image bytes (EXIF orientation applied). Answer: {"w", "h", "hfov": null, "depth": base64 float16
row-major, 0 = no depth, "model", "relative": true}, at most MAX_SIDE px on the longer side.
PointDiT predicts a point map centred on its mean point and divided by the mean distance, so its depth is RELATIVE:
true depth = a * depth + b with unknown a > 0 and b. The map is shifted only far enough to stay > 0 (0 still means
"no depth"); a caller must fit both a and b, a single scale is not enough. Sky (PointDiT's own rule: norm of the raw
output > 2.9) and non-finite pixels are 0.
"""
import argparse, base64, glob, io, os, sys
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

MAX_SIDE = 384  # answer size (longer side, px), as moge_server.py
VARIANTS = {  # --model, --feature_embedding_type, --proj_dropout, checkpoint: as pointdit scripts/demo_{l,h}_512.sh
    "L": ("PointDiT-L/16", "dinov3_vitl16", "0.0", "pointditl-512-mixdata-nodinov3-240c1a4f.pth"),
    "H": ("PointDiT-H/16", "dinov3_vith16plus", "0.2", "pointdith-512-mixdata-nodinov3-cb01dd3b.pth"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="L", choices=VARIANTS)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8002)
ap.add_argument("--check", nargs=2, metavar=("PLY", "IMAGE"))
args = ap.parse_args()

PDIR = os.path.abspath(os.environ.get("POINTDIT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pointdit")))
sys.path.insert(0, PDIR)
from main import get_args_parser  # noqa: E402  (PointDiT's own CLI, so every default matches its demo)
from denoiser import Denoiser  # noqa: E402

torch.backends.cudnn.benchmark = True  # as PointDiT's main.py: cuDNN's kernel choice changes the bf16 result on some GPUs
name, emb, drop, ckpt = VARIANTS[args.variant]
pargs = get_args_parser().parse_args(["--model", name, "--feature_embedding_type", emb, "--proj_dropout", drop,
                                      "--img_size", "512", "--num_sampling_steps", "3", "--evaluate_gen"])
model = Denoiser(pargs)
# The constructor builds DINOv3 with random weights; load the real ones as PointDiT's main.py does.
vit = emb.split("_")[-1]
dino = glob.glob(os.path.join(os.environ.get("DINOV3_WEIGHTS_DIR", os.path.join(PDIR, "pretrained", "dinov3")),
                              f"dinov3_{vit}_pretrain_lvd1689m-*.pth"))
assert len(dino) == 1, f"need exactly one DINOv3 {vit} weight file, found {dino}"
model.net.y_embedder.load_state_dict(torch.load(dino[0], map_location="cpu"), strict=True)
ck = torch.load(os.path.join(PDIR, "pretrained", ckpt), map_location="cpu", weights_only=False)
bad = model.load_state_dict(ck["model"], strict=False)
prefix = (ck.get("dinov3_stripped") or {}).get("prefix", "net.y_embedder.")
assert not bad.unexpected_keys and all(k.startswith(prefix) for k in bad.missing_keys), bad
with torch.no_grad():  # evaluate the EMA weights (PointDiT's "Switch to ema"); the stripped DINOv3 keeps its own
    for n, p in model.named_parameters():
        if n in ck["model_ema1"]:
            p.copy_(ck["model_ema1"][n])
del ck
model = model.to("cuda").eval()


def predict(im):
    """PIL RGB -> raw PointDiT point map (3, h, w) float32 at the model's resolution (OpenCV frame: z forward), and
    PointDiT's sky mask. Same steps as its engine.py for wild images: [-1, 1], resize to the 32x32-token budget with the
    aspect ratio kept, 3 Euler steps from zeros under bf16 autocast."""
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to("cuda")
    x = x * 2.0 - 1.0
    H, W = x.shape[-2:]
    ps = model.net.patch_size
    k = (((pargs.img_size // ps) ** 2 * ps ** 2) / (H * W)) ** 0.5
    h, w = max(ps, int(round(H * k / ps)) * ps), max(ps, int(round(W * k / ps)) * ps)
    if (h, w) != (H, W):
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        # generate returns a (tensor, steps) tuple only with return_intermediate_steps=True
        pc = cast(torch.Tensor, model.generate(x)).float()[0]
    sky = pc.norm(dim=0) > pargs.remove_sky_threshold
    return pc, sky


def relative_depth(pc, sky):
    """z shifted to stay > 0 on valid pixels (shortcut: the offset is arbitrary, the caller fits a*d + b), 0 elsewhere."""
    z = pc[2]
    ok = ~sky & torch.isfinite(z)
    if not ok.any():
        return torch.zeros_like(z)
    lo, hi = z[ok].min(), z[ok].max()
    return torch.where(ok, z - lo + 0.05 * (hi - lo) + 1e-3, torch.zeros_like(z))


if args.check:  # sidecar z must equal the demo's .ply (save_single_point_cloud flips y and z, keeps ~flying & ~sky)
    import trimesh
    from util.viz_pointcloud import depth_flying_points
    ply, img = args.check
    pc, sky = predict(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
    z = pc[2].cpu().numpy()
    keep = ~depth_flying_points(z, rtol=pargs.depth_edge_rtol) & ~sky.cpu().numpy()
    ref = -np.asarray(trimesh.load(ply, process=False).vertices)[:, 2]
    assert keep.sum() == len(ref), (f"kept {keep.sum()} pixels, the .ply has {len(ref)}: use a 512x512 image and a .ply made on "
                                    "the same GPU model (bf16 differs across GPUs, which moves a few pixels across the masks)")
    diff = np.abs(z[keep] - ref)
    print(f"check: {len(ref)} points, max |dz| {diff.max():.2e}, median {np.median(diff):.2e}, z range {ref.min():.3f}..{ref.max():.3f}")
    assert diff.max() < 1e-3, "sidecar depth differs from the PointDiT demo"
    d = relative_depth(pc, sky)
    assert (d[~sky] > 0).all() and (d[sky] == 0).all()
    print("CHECK_OK")
    sys.exit(0)

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402

app = FastAPI()


@app.post("/depth")
async def depth(request: Request):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(await request.body()))).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"not an image: {e}")
    pc, sky = predict(im)
    d = relative_depth(pc, sky)
    h, w = d.shape
    k = MAX_SIDE / max(w, h)
    if k < 1:  # nearest keeps 0 (no depth) from bleeding into valid pixels
        h, w = round(h * k), round(w * k)
        d = F.interpolate(d[None, None], size=(h, w), mode="nearest")[0, 0]
    return {"w": w, "h": h, "hfov": None, "model": name.split("/")[0], "relative": True,
            "depth": base64.b64encode(d.cpu().numpy().astype(np.float16).tobytes()).decode()}


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port)
