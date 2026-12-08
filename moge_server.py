#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.14.1", "torchvision", "numpy", "pillow", "huggingface_hub", "fastapi", "uvicorn",
#   "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a",
# ]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Dense metric depth sidecar for the Molmo3 app: MoGe-3 ViT-L (fp16) behind one endpoint.

    ./moge_server.py [--port 8001]

Its own process because server.py's pins (torch 2.11, transformers 5.5.3) must not move, and the MoGe-3 setup that is
known to work (Apollo-Spatial-VLM setup.sh) needs torch 2.14.1 (torch 2.15's Triton can't build FlexGEMM). Linux + NVIDIA only.

POST /depth: body = image bytes (EXIF orientation applied), optional ?hfov= degrees (else MoGe estimates it).
Answer: {"w", "h", "hfov", "depth": base64 float16 row-major, metres along the camera axis, 0 = no depth}, at most
MAX_SIDE px on the longer side.
"""
import argparse, base64, io, math

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from huggingface_hub import hf_hub_download
from moge.model.v3 import MoGeModel
from PIL import Image, ImageOps

MAX_IN, MAX_SIDE = 1024, 384  # inference input and answer size (longer side, px)

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8001)
args = ap.parse_args()

model = MoGeModel.from_pretrained(hf_hub_download("Ruicheng/moge-3-vitl", "model.pt")).to("cuda").eval()
app = FastAPI()


@app.post("/depth")
async def depth(request: Request, hfov: float = 0):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(await request.body()))).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"not an image: {e}")
    if not 0 <= hfov < 180:
        raise HTTPException(400, "hfov must be 0..180 degrees (0 = estimate)")
    im.thumbnail((MAX_IN, MAX_IN))
    x = torch.tensor(np.asarray(im) / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
    with torch.inference_mode():
        out = model.infer(x, fov_x=hfov or None, use_fp16=True)
    d = out["depth"].float()
    d = torch.where(out["mask"].bool() & torch.isfinite(d), d, torch.zeros_like(d))
    h, w = d.shape
    k = MAX_SIDE / max(w, h)
    if k < 1:  # nearest keeps 0 (no depth) from bleeding into valid pixels
        h, w = round(h * k), round(w * k)
        d = torch.nn.functional.interpolate(d[None, None], size=(h, w), mode="nearest")[0, 0]
    fx = float(out["intrinsics"][0, 0])  # normalized by the image width
    return {"w": w, "h": h, "hfov": math.degrees(2 * math.atan(0.5 / fx)),
            "depth": base64.b64encode(d.cpu().numpy().astype(np.float16).tobytes()).decode()}


if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port)
