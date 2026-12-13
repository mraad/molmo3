#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.11.*", "torchvision", "transformers==5.5.3", "numpy", "pillow",
#   "fastapi", "uvicorn", "python-multipart",
# ]
# [tool.uv]
# # The versions the model card tested. transformers 5.26 loads the remote code but decodes garbage ("< 9 9 9 ...").
# exclude-newer = "2026-04-12T00:00:00Z"
# ///
"""Molmo3 inference server (8B and 4B). Serves the Three.js app in ./static and one /api/generate endpoint.

    ./server.py [--model 8B|4B] [--port 8000] [--max-crops 8]

`--model` is loaded at startup; the other one loads on the first request that names it.
Device: CUDA if present, else Apple MPS, else CPU.
"""
import argparse, base64, io, json, os, re, signal, subprocess, tempfile, threading, time, urllib.error, urllib.request

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for any op MPS lacks

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.generation.streamers import BaseStreamer

# key -> (repo, commit). The commit pins the weights and the remote code that trust_remote_code runs.
MODELS = {
    "8B": ("allenai/Molmo3-8B", "c142d44cd6a01715a847701b4e6c6c40a5476590"),
    "4B": ("allenai/Molmo3-4B", "59552be9728184f8ed4a852100119619032ee864"),
}
# A request with `chunk` splits its points into at most MAX_CHUNKS conversations, generated as one batch.
MAX_CHUNKS = 32
MAX_IMAGES, MAX_FRAMES = 7, 128  # reference image and six target views
# Memory budget per request, checked from file sizes and image headers before any pixels are decoded.
# 64 MP is 128 app frames (640x480) or five 12 MP photos: ~190 MB as RGB, twice that while a video is stacked.
# Each request keeps one decoded copy of its images (two for a video, while its frames are stacked).
MAX_FILE_BYTES, MAX_REQUEST_BYTES = 32 << 20, 256 << 20
MAX_IMAGE_PIXELS, MAX_REQUEST_PIXELS = 25_000_000, 64_000_000

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=list(MODELS), default="8B", help="loaded at startup, and the default for requests")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--max-crops", type=int, default=8, help="card: 8 default, 24 used in official evals")
ap.add_argument("--moge-url", default="http://127.0.0.1:8001", help="moge_server.py, for /api/dense_depth")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float32 if device == "cpu" else torch.bfloat16
lock = threading.Lock()  # one load or generate at a time: one device
loaded = {}  # MODELS key -> (processor, model); a loaded model stays in memory


def load(name):
    """The (processor, model) pair of one MODELS key, loaded on first use. Call it under `lock` once the server runs."""
    if name not in loaded:
        repo, revision = MODELS[name]
        print(f"loading {repo} on {device} ({dtype})", flush=True)
        t0 = time.time()
        processor = AutoProcessor.from_pretrained(repo, revision=revision, trust_remote_code=True, max_crops=args.max_crops)
        model = AutoModelForImageTextToText.from_pretrained(repo, revision=revision, trust_remote_code=True, dtype=dtype).to(device).eval()
        loaded[name] = (processor, model)
        print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    return loaded[name]


load(args.model)
app = FastAPI(version="0.1.1")
# Keep recent counters so a queued client cannot mistake another grid for its own.
progress = {"tokens": 0, "max_new_tokens": 0}
recent_progress = {}


class Progress(BaseStreamer):
    """Counts new tokens into `progress`. generate() puts the prompt once, then one token per step."""
    def __init__(self, max_new_tokens, request_id):
        global progress
        self.prompt = True
        progress = {"tokens": 0, "max_new_tokens": max_new_tokens}
        if request_id:
            recent_progress.pop(request_id, None)
            recent_progress[request_id] = progress
            if len(recent_progress) > 32:
                del recent_progress[next(iter(recent_progress))]

    def put(self, value):
        if self.prompt:
            self.prompt = False
        else:
            progress["tokens"] += 1

    def end(self):
        pass


def rgb(im):
    """Decoded RGB pixels of a lazily opened image, without a copy when it already is RGB."""
    ImageOps.exif_transpose(im, in_place=True)  # Match the orientation used by browser image decoders.
    return im if im.mode == "RGB" else im.convert("RGB")


def frame(im):
    """One video frame as an RGB array; the decoded image is freed at once, so frames are not held twice."""
    a = np.asarray(rgb(im))
    im.close()
    return a


def mask_png(processor, rle) -> str:
    mask = processor.rle_to_mask(rle)
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, "L").save(buf, "PNG")  # mask is boolean: no int64 temporary
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


DOPOINTS_CODES_RE = re.compile(r'<dopoints coords="[^"]*<\|POINT_LOC\|>([^<"]*)')


def decode(processor, ids, grounding, media, intrinsics):
    """`processor.decode`, plus DoPoints: the processor leaves `<dopoints>` tags undecoded, so decode them
    as `<points>` tags. shortcut: assumes a DoPoints answer has no plain `<points>` tags; drop this once
    the processor decodes `<dopoints>` itself. `media` is `{"images": [...]}` or `{"video": {...}}`."""
    raw = processor.decode(ids, mode="string")
    if "<dopoints" not in raw:
        return processor.decode_text(raw, grounding, intrinsics=intrinsics, **media)
    doc = processor.decode_text(raw.replace("<dopoints coords=", "<points coords=").replace("</dopoints>", "</points>"),
                                grounding, intrinsics=intrinsics, **media)
    # Numbers after each step's point: its id, then (tech report p.51) a flag and a unit motion (dx, dy, dz). Kept raw.
    codes = iter(DOPOINTS_CODES_RE.findall(raw))
    for el in doc["multi_modal"]:
        if el["type"] == "points":
            el.update(type="dopoints", motion_codes=next(codes, "").split())
    doc["text"] = doc["text"].replace("<points id=", "<dopoints id=").replace("</points>", "</dopoints>")
    return doc


@app.post("/api/generate")
def generate(image: list[UploadFile] = File(...), prompt: str = Form(...), model: str = Form(args.model),
             points: str = Form(""), times: str = Form(""), hfov: float = Form(0), vfov: float = Form(0),
             max_new_tokens: int = Form(512), chunk: int = Form(0), request_id: str = Form("", max_length=64)):
    """`image`: 1 to 7 images (repeat the field), or with `times` the frames of one video.
    `model`: a MODELS key. `points`: JSON list of {x_norm, y_norm, mm_ix?, time?}; rendered as a tag at
    `{points}` in the prompt (or appended). `mm_ix` is the image index, `time` the video time in seconds.
    `times`: JSON list of seconds, one per frame. `hfov`/`vfov` (degrees): the known camera of the first
    image (or of the video), used to lift 3D boxes into camera coordinates. `chunk`: if there are more points,
    split them into equal chunks of at most this size, ask the prompt once per chunk in one batched generate,
    and merge the answers (one request with 144 points returned no depths; 36 per chunk worked)."""
    if model not in MODELS:
        raise HTTPException(400, f"model must be one of {list(MODELS)}")
    if len(image) > (MAX_FRAMES if times else MAX_IMAGES):
        raise HTTPException(400, f"send 1..{MAX_IMAGES} images, or 1..{MAX_FRAMES} frames with `times`")
    sizes = [f.size or 0 for f in image]
    if max(sizes) > MAX_FILE_BYTES or sum(sizes) > MAX_REQUEST_BYTES:
        raise HTTPException(413, f"files must be at most {MAX_FILE_BYTES >> 20} MB each, {MAX_REQUEST_BYTES >> 20} MB in all")
    try:
        opened = [Image.open(f.file) for f in image]  # lazy: reads the header, not the pixels
    except Exception as e:
        raise HTTPException(400, f"not an image: {e}")
    pixels = [w * h for w, h in (im.size for im in opened)]
    if max(pixels) > MAX_IMAGE_PIXELS or sum(pixels) > MAX_REQUEST_PIXELS:
        raise HTTPException(413, f"images must be at most {MAX_IMAGE_PIXELS // 10**6} MP each, {MAX_REQUEST_PIXELS // 10**6} MP in all")
    if not 1 <= max_new_tokens <= 8192:
        raise HTTPException(400, "max_new_tokens must be 1..8192")
    if not (0 <= hfov < 180 and 0 <= vfov < 180):
        raise HTTPException(400, "hfov and vfov must be 0..180 degrees (0 = unknown)")
    try:
        pts = [{"mm_ix": int(p.get("mm_ix", 0)), "time": float(p.get("time", 0)),
                "x_norm": float(p["x_norm"]), "y_norm": float(p["y_norm"])} for p in json.loads(points or "[]")]
    except Exception as e:
        raise HTTPException(400, f"bad points: {e}")
    if any(not (0 <= p["x_norm"] <= 1 and 0 <= p["y_norm"] <= 1 and np.isfinite(p["time"])
                and 0 <= p["mm_ix"] < (1 if times else len(image))) for p in pts):
        raise HTTPException(400, "points need normalized coordinates, a finite time and a valid image index")
    if chunk < 0:
        raise HTTPException(400, "chunk must be 0 (no split) or more")
    parts = [pts]
    if pts and chunk and len(pts) > chunk:
        k = -(-len(pts) // chunk)
        if k > MAX_CHUNKS:
            raise HTTPException(400, f"chunk gives {k} chunks; at most {MAX_CHUNKS}")
        parts = [pts[i * len(pts) // k:(i + 1) * len(pts) // k] for i in range(k)]
    if times:  # the images are the frames of one video
        try:
            stamps = [float(t) for t in json.loads(times)]
        except Exception as e:
            raise HTTPException(400, f"bad times: {e}")
        if not (len(stamps) == len(opened) and all(np.isfinite(stamps))):
            raise HTTPException(400, f"a video needs 1..{MAX_FRAMES} frames of one size and one finite time per frame")
    kind = "video" if times else "image"
    n_media = len(opened) if kind == "image" else 1  # N images, or one video
    intrinsics = None
    if hfov > 0 and vfov > 0:  # the known FoV belongs to the first image (or the one video) only
        intrinsics = [(hfov, vfov)] + [None] * (n_media - 1)

    with lock:  # decode pixels here too, so only one request at a time holds decoded frames
        try:
            if kind == "video":
                frames = [frame(im) for im in opened]
                if len({a.shape for a in frames}) != 1:
                    raise ValueError("video frames must have the same displayed size")
                size0 = frames[0].shape[1::-1]
                video = {"frames": np.stack(frames), "timestamps": np.array(stamps)}
                del frames
                media, sent = {"video": video}, {"videos": [video]}
            else:
                imgs = [rgb(im) for im in opened]
                size0 = imgs[0].size
                media, sent = {"images": imgs}, {"images": imgs}
        except Exception as e:  # e.g. a truncated file whose header was fine
            raise HTTPException(400, f"not an image: {e}")
        del opened  # only the decoded copies above stay alive
        processor, net = load(model)  # one model's processor never decodes the other model's output
        convs, prompts = [], []
        for part in parts:  # one conversation per chunk of points; without chunks, one conversation
            text, grounding = prompt, None
            if part:
                try:
                    tag, grounding = processor.encode_document({"type": "points", "coordinates": part}, **sent)
                except ValueError as e:  # e.g. mm_ix names an image that was not sent
                    raise HTTPException(400, f"bad points: {e}")
                text = prompt.replace("{points}", tag) if "{points}" in prompt else f"{prompt} {tag}"
            message = {"role": "user", "content": [{"type": kind}] * n_media + [{"type": "text", "text": text}]}
            if grounding is not None:
                message["grounding"] = grounding
            convs.append([message]); prompts.append(text)
        t = time.time()
        # The processor takes the media of each conversation in order, so every conversation gets its own copy.
        inputs = processor.apply_chat_template(convs, tokenize=True, **{k: v * len(convs) for k, v in sent.items()}).to(device)
        with torch.inference_mode():
            out = net.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                               return_dict_in_generate=True, streamer=Progress(max_new_tokens, request_id))
        start = inputs["input_ids"].shape[1]  # left-padded, so every answer starts here
        docs = [decode(processor, out.sequences[b, start:], out.grounding[b], media, intrinsics) for b in range(len(convs))]
        doc = dict(docs[0], text="\n".join(d["text"] for d in docs), multi_modal=[e for d in docs for e in d["multi_modal"]])
        steps = out.sequences.shape[1] - start  # generation steps: the new tokens of the longest answer
        secs = time.time() - t
    for el in doc.get("multi_modal", []):
        if el.get("type") == "segmentation":
            el["mask_png"] = [mask_png(processor, r) for r in el.get("masks") or []]
    doc.update(model=model, prompt="\n".join(prompts), image_size=list(size0), seconds=round(secs, 2), new_tokens=int(steps),
               chunks=len(convs))
    print(f"{secs:6.1f}s {steps:4d} tok  {model} {len(image)} {kind} x{len(convs)}  {prompts[0][:80]!r}", flush=True)
    return Response(json.dumps(doc, default=float), media_type="application/json")


@app.get("/api/progress")
def get_progress(request_id: str = ""):
    """New tokens of the running generation (or of the last one), and its max_new_tokens."""
    return recent_progress.get(request_id, {"tokens": 0, "max_new_tokens": 0}) if request_id else progress


@app.post("/api/dense_depth")
def dense_depth(image: UploadFile = File(...)):
    """Forward one image to moge_server.py (its own process and pins): dense metric depth, float16, 0 = no depth."""
    data = image.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"files must be at most {MAX_FILE_BYTES >> 20} MB each")
    try:  # the same pixel limit as /api/generate, from the header, before the sidecar decodes anything
        w, h = Image.open(io.BytesIO(data)).size
    except Image.DecompressionBombError:
        w = h = MAX_IMAGE_PIXELS  # far over the limit: PIL refuses it from the header
    except Exception as e:
        raise HTTPException(400, f"not an image: {e}")
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(413, f"images must be at most {MAX_IMAGE_PIXELS // 10**6} MP each")
    req = urllib.request.Request(f"{args.moge_url}/depth", data=data, method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return Response(r.read(), media_type="application/json")
    except urllib.error.HTTPError as e:
        raise HTTPException(e.code, e.read().decode(errors="replace"))
    except OSError as e:  # the sidecar is optional: 200, so the browser logs no error and the app falls back to IDW
        return {"error": f"dense depth server not reachable at {args.moge_url} ({e.__class__.__name__})"}


sfm_lock = threading.Lock()


@app.post("/api/reconstruct")
def reconstruct(image: list[UploadFile] = File(...)):
    """Run CPU structure from motion in a separate uv environment, with server-generated filenames."""
    if not 2 <= len(image) <= MAX_IMAGES:
        raise HTTPException(400, "select 2–7 overlapping images")
    if any((f.size or 0) > MAX_FILE_BYTES for f in image):
        raise HTTPException(413, "image too large")
    with sfm_lock, tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "images")
        os.mkdir(folder)
        total = 0
        for i, f in enumerate(image):
            try:
                im = Image.open(f.file)
                total += im.width * im.height
                if im.width * im.height > MAX_IMAGE_PIXELS or total > MAX_REQUEST_PIXELS:
                    raise HTTPException(413, "too many pixels")
                im = rgb(im)
                im.thumbnail((1600, 1600))
                im.save(os.path.join(folder, f"{i}.png"))
            except (OSError, ValueError, Image.DecompressionBombError):
                raise HTTPException(400, "cannot decode image")
        try:
            # Own process group: uv does not forward SIGKILL, so killing uv alone leaves the sfm.py worker running.
            p = subprocess.Popen(["uv", "run", "--script", os.path.join(os.path.dirname(__file__), "sfm.py"), root],
                                 stdout=subprocess.PIPE, start_new_session=True)
            try:
                out, _ = p.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)  # the whole group dies before the lock and temp dir are released
                p.communicate()
                raise HTTPException(504, "reconstruction timed out")
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, p.args)
        except (OSError, subprocess.CalledProcessError):
            raise HTTPException(503, "reconstruction failed, check the server log and uv installation")
        if not out.strip():
            raise HTTPException(422, "could not register all views, try overlapping photos taken from different positions")
        return Response(out, media_type="application/json")


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"), html=True))

if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port)
