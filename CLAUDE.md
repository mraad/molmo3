# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Local server for [allenai/Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) and Molmo3-4B plus a vanilla-JS Three.js app that shows their 2D/3D outputs around the model camera. Input: one image, 2–7 images (multi-view), or one video. See `README.md` for the API and app tour.

## Commands

```bash
./server.py [--model 8B|4B] # uv script: installs pinned deps, loads the model (8B ~17 GB, 4B ~10 GB bf16), serves :8000
./smoke.sh                  # needs a running server: 12 single-image cases (one is a chunked 12x12 grid), 7 bad requests, multi-view, video -> results/*.json
tests/e2e.py                # needs a running server: headless Chrome drives the app, asserts, saves results/shots/
MODEL=4B ./smoke.sh; tests/e2e.py --model 4B   # the same on 4B -> results/4B/ (the server lazy-loads 4B)
tests/e2e.py IMAGE --url http://host:port/
```

- GPU serving runs on `spark-c`, reached as ssh host `spark3` since 2026-12-13 (DGX Spark GB10, aarch64, CUDA 13; pinned torch resolves to 2.11.0+cu130 and works). Run it in tmux `molmo3` with `PATH=$HOME/.local/bin:$PATH` (uv is not on the non-login PATH) and `HF_MODULES_CACHE=$HOME/GWorkspace/molmo3/.hf_modules` (the default modules dir there is root-owned), log to `logs/server.log`, reach it with `ssh -N -L 8000:127.0.0.1:8000 spark3`. Full steps: README / `docs/index.html`.
- There is no build, lint or unit-test step. Every test needs the real model, so start `./server.py` with `run_in_background` and stop it when done.
- No single-test switch. To try one prompt, curl the endpoint (use `--form-string` for text):
  `curl -sf -F image=@test-images/sk_coffee.png --form-string "prompt=Point to the spoon." http://127.0.0.1:8000/api/generate`
- Timing on an M4 Max: short grounding answers take 2–8 s, a caption about 13 s, and a depth grid about 1 s per point. On spark-c short 8B answers are ~1 s faster, long ones the same, and 4B takes 0.6–0.7 of the 8B time; e2e took about 2 minutes (8B) there. M4 Max results are kept in `results/m4max/`.
- AWS GPU nodes `gpu-a` (4 GPUs) and `gpu-c` (8 GPUs, RTX PRO 6000, x86_64): start with `env -u LD_LIBRARY_PATH` (the system CUDA path makes `import torch` hang) and `HF_HOME=/opt/dlami/nvme/molmo3-hf` (small home disk). gpu-c is ~4x spark-c per request; there 4B is no faster than 8B. `OUT=results/gpu-c` keeps another node's smoke results apart. `tests/bench_depth.py` benchmarks the depth grid batched / on G GPUs: batching 4 chunks on one GPU gives 3.7x, extra GPUs add little for one user (docs 7.4). The server still uses one GPU and one request.
- `moge_server.py` (dense depth sidecar, port 8001) has its own pins (torch 2.14.1, MoGe commit `74fbce0`, from Apollo-Spatial-VLM's tested setup); Linux + NVIDIA only. `tests/depth_eval.py` scores IDW vs MoGe vs MoGe × s on DIODE val (data on gpu-c at `/opt/dlami/nvme/diode`, a seeded 50+50 subset copied from spark-a's Apollo checkout). Result: `docs/LITERATURE.md` 6. `tests/depth_input_eval.py` (same data and servers) asks Molmo3 for point depth with the MoGe map drawn as a 2nd image; no clear gain, not in the app (`docs/LITERATURE.md` 7). Molmo3's real depth-input layer (paper B.4) is not in the released weights or HF code. `pointdit_server.py` (ports 8002/8003, evaluation only) serves PointDiT-L/-H (DINOv3) with the same `POST /depth` contract but relative depth (`"relative": true`, fit a·map + b); it reads a sibling `../pointdit` checkout (branch `fix/wild-images-exif`+, gated DINOv3 weights in its `pretrained/dinov3/`, never copy them here) and `--check PLY IMAGE` must print `CHECK_OK`. `tests/depth_eval.py --dense name=url,...` queries sidecars directly; rows `NAME_s`/`NAME_ab`/`NAME_oracle_{s,ab}` (old `oracle` = `moge_oracle_s`). Result: tie indoors, worse outdoors on gpu-b and spark-c, not in the app (`docs/LITERATURE.md` 8). spark-c needs `TRITON_CACHE_DIR` for `moge_server.py` (root-owned `~/.triton/cache`).
- `static/` is served from spark-c's copy: rsync after every app edit, or the browser gets the old app.
- 4B, multi-view and video were verified on spark-c (CUDA) only, not on MPS. To download the 4B weights (19.5 GB) ahead of use, start once with `--model 4B`. spark-c has no ffmpeg: make test clips on the Mac.

## Version pins (do not loosen)

`server.py` pins `transformers==5.5.3` and `torch==2.11.*`, plus uv `exclude-newer = 2026-04-12`, and `MODELS` pins each model repo to a commit (8B `c142d44…`, 4B `59552be…`), which also pins the `trust_remote_code` code. The two repos share the same remote code; multi-image and video work under these pins. With transformers 5.26 the model loads but every answer decodes as `< 9 9 9 ...`. Newer transitive packages (e.g. `kernels`) break 5.5.3 at import. If the env breaks, delete the cached uv env rather than bumping versions.

## Architecture

**Server (`server.py`).** There is one model endpoint, `POST /api/generate`, that serves every task: the prompt alone selects the task. `GET /api/progress` returns the token count of the running generation (a `Progress` streamer passed to `generate`; no lock); `showProgress` in the app turns it into the depth progress bar at 12 tokens per depth point. `MODELS` maps the keys `8B`/`4B` to (repo, commit); `load(name)` fills `loaded[name] = (processor, model)`, at startup for `--model` and lazily (under the lock) for the other. The `model` form field is a key, never a repo id, and each answer is decoded with its own model's processor. `image` repeats for 1–7 images (one `{"type": "image"}` item each, before the text). With a `times` field the images are the frames of one video: the server stacks them into `{"frames", "timestamps"}` and sends one `{"type": "video"}` item (no video decoder needed; at most 128 frames of one size). Clicked points are encoded with `processor.encode_document` (inside the lock; a bad `mm_ix` gives 400) and replace `{points}` in the prompt; a point carries `mm_ix` (image) or `time` (video). `hfov`/`vfov` are passed as the first image's intrinsics to `processor.decode_text` so 3D boxes are lifted with a known camera. One global lock serializes loading and generation. With `chunk`, the points are split into equal chunks (at most `MAX_CHUNKS` = 32), one conversation each, generated as one left-padded batch and merged (`chunks` in the answer); `new_tokens` and the progress count are generation steps. The app sends depth grids (N 2 to 32) with `chunk=36` (`DEPTH_CHUNK`): 144 points in one conversation returned depth -1 for all points on a 10 MP photo. The processor leaves `<dopoints>` undecoded, so `decode()` renames them to `<points>`, runs the public `decode_text`, and relabels the elements as `dopoints` (this is a marked `shortcut:`). `POST /api/reconstruct` runs `sfm.py` (pycolmap 4.2.1, no Linux aarch64 wheel) through `uv` under its own `sfm_lock`, in a new session; on the 180 s timeout it kills the whole process group, because uv does not forward SIGKILL and an orphaned worker kept the stdout pipe open.

**Model output facts the app depends on.**
- Points come back sorted by position, not in input order.
- There is no dense depth map. "Detect depth" asks for the FoV, then for depth at an N×N grid (`What is the depth of {points}?`), and the app interpolates the samples (IDW).
- Element types: `points`, `points_3d` (meters), `points_normal`, `segmentation` (the server adds `mask_png`), `bounding_boxes_3d`, `camera_intrinsics`, and for a video `video_points` / `video_tracks` (`time` in seconds, `object_id`; no masks).
- Every coordinate has `mm_ix` (image index). With several images a segmentation element has `mm_ids` (image per mask). A video coordinate has `mm_ix` 0 and a `time` equal to one of the sent frame times.
- Multi-view prompt: `Track this point from Image 1 through all N images: {points}`. The answer has one line per image (`Image 2: <points …/>` or `not visible.`), one `points` element per image.

**Coordinate frame (`static/app.js`).** The model camera frame is x right, y down, z forward. The scene is that frame flipped by D = diag(1, −1, −1), so the camera sits at the origin looking down −Z. A box rotation becomes D·R·D. `unproject(u, v, d)` is the single 2D→3D path.

**App data flow.**
- `state` holds the uploads (`files` to send, `imgs` to draw, `times` for a video), the shown view (`view`), FoV, depth samples, clicks and the last answer (`state.doc`).
- Views: image 1 (index 0) owns the 3D scene, FoV and depth; `detectDepth` sends only the first file. Other images and all video frames are 2D only. `setView(i)` resizes the canvas and opens the 2D view for `i > 0`; going back to 3D selects view 0. `viewOf(c)` maps a click or answer coordinate to its view (`mm_ix`, or the frame nearest to `time`). Overlays and masks carry `.view` (none = all views, used for video track paths), and `redraw` draws only the current view's marks.
- A video is sampled in the browser by `sampleVideo` (every 0.5 s, or evenly spaced beyond the `#frames` limit; 640 px wide JPEG frames).
- Distance labels: `distLabel` gives a point overlay its `label`: the model's depth, else `~` + `depthAt` on image 1, else none. A 3D box center is labeled with its z. This is depth along the camera axis, not the straight-line distance.
- Nothing resets when `#model` changes; FoV and depth from the other model stay until "Detect depth" runs again.
- `showDoc` handles a new answer: it decodes the masks once and adopts the answer's camera if no FoV is known yet.
- Dense depth: `detectDepth` also calls `fetchDense` (`/api/dense_depth` -> `server.py` -> `moge_server.py`, MoGe-3 L, float16 at 384 px). `state.dense = {w, h, map, s}` with s = median(Molmo3 depth / MoGe depth) at the samples; `interpolateDepth` returns the bilinear map × s (`denseAt`; at a mask edge the nearest valid map pixel within 3 px, never IDW, which made spikes), and `hasDepthCell` needs the Molmo3 grid cell and MoGe's mask. No sidecar or no overlap: `state.dense = null` and IDW, as before. The splat cut is scale-invariant, so s does not change the cut count.
- `rebuildScene` runs whenever depth or FoV changes. It rebuilds the camera, the frustum and the depth surface (and, when "Splats" is on, `buildSplats`: one Spark Gaussian per sample of image 1 at the surface depth; splats stretched > `SPLAT_MAX_STRETCH` along the view ray are cut at depth breaks; `state.splats` holds `count` and `cut`), then calls `placeResults`.
- `placeResults` (sync) rebuilds the 3D results, the 2D overlays and the answer text from `state.doc`. Placement belongs here, so results follow depth and FoV changes. Only view-0 results of an image upload go into the 3D scene.
- The "2D image" toggle shows `#flat`, a large copy of `#preview` made at the end of `redraw()`. 3D boxes reach 2D as `segs` overlays (edges projected with `project()`, the inverse of `unproject`).
- The `#preview` canvas is also the CanvasTexture. Rendering is on demand through `requestRender()`; nothing runs a frame loop. Spark (2.4.0, needs Three.js >= 0.180; the import map loads 0.186.1) sorts splats in a worker and calls `onDirty` -> `requestRender()` for the next frame.
- Once an FoV is known it is kept for the whole image (the model gives different FoVs per task) and is appended to the 3D-box prompt.
- `window.app = { scene, results, state, depthAt }` is what `tests/e2e.py` evaluates against (also `state.overlays[].view/.label`, `state.imgs`, `state.times`, `state.view`, `state.clicks`). Keep those names, or update the test with them.

**Task presets** live in `PRESETS` in `app.js`. The prompts follow the model card. Trajectory accepts an ordered trace or a JSON array of normalized 0–1000 waypoints. DoPoints shows numbered anchors and valid camera-frame motion arrows.

## Other files

- `test-images/`: scikit-image and COCO test images and the test clip `coffee_pan.mp4`, with sources, the ffmpeg command and the license note in `SOURCES.md`. The tests use the stereo pair `sk_motorcycle_left/right.png` for multi-view (same row, x shifts left) and the clip for video.
- `tasks/lessons.md`: past mistakes. Read it first.
