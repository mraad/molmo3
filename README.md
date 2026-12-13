# Molmo3 (8B / 4B) local server + Three.js 3D explorer

Runs [allenai/Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) and [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B)
locally and shows their 2D/3D outputs in a Three.js scene. Input: one image, 2–7 images of one scene (multi-view), or one video.
Full documentation: `docs/index.html`. [User guide with examples](docs/USER_GUIDE.md). [Check toaster instructions on a phone photo](docs/PHONE_PHOTO.md). [Literature review and next steps](docs/LITERATURE.md). [Dense depth: setup, use, before and after](docs/DENSE_DEPTH.md). Model background: the Ai2 blog post [Molmo 3](https://allenai.org/blog/molmo3).

## Reconstruct overlapping photos

Choose **Notre-Dame · 2 views** for the included Paris example, then **Reconstruct views**.
Choose **Florence Duomo** to try depth and grounding on one image. The three [CC0 photos and
their sources](test-images/SOURCES.md#landmark-photographs-bundled-with-the-app) are bundled locally.
With the server running, `uv run tests/landmark.py` exercises both examples in Chrome.

| Notre-Dame, fotokoci | Notre-Dame, Gary Todd | Florence, Jebulon |
| --- | --- | --- |
| <img src="static/examples/notre-dame-1.jpg" height="150" alt="West façade from the square"> | <img src="static/examples/notre-dame-2.jpg" height="150" alt="West façade and south side"> | <img src="static/examples/duomo.jpg" height="150" alt="Marble façade of Florence Cathedral"> |

For your own scene, upload 2–7 overlapping photos of a static scene from different positions. Choose **Reconstruct views**.
The app shows a colored sparse point cloud and the estimated camera frusta. The gold one is image 1.
Drag to orbit. **Back to image 1 scene** returns to the original mesh and overlays.
Changing the upload clears the reconstruction. Pure rotation, repeated photos, moving objects
and featureless walls can prevent registration. If any camera fails to register, try a smaller subset.

**Estimate scale** asks the selected Molmo3 model for depth at up to nine central features triangulated
in image 1. The app pairs replies by position, uses each feature at most once and requires six valid
matches. The median ratio of predicted to triangulated camera-axis depth rescales the points and cameras.
The displayed baseline estimates the distance between the first and last camera positions.
A small pixel reprojection error indicates alignment across photos. It cannot validate absolute scale.

`POST /api/reconstruct` accepts repeated `image` fields under the same upload limits as generation.
The server corrects orientation and limits the long edge to 1600 px. It runs [COLMAP](https://github.com/colmap/colmap)
on CPU via `sfm.py`. The first use needs `uv` on PATH and network access to install PyCOLMAP 4.2.1
in a separate Python 3.12 environment. PyCOLMAP 4.2.1 has wheels only for Linux x86_64, macOS arm64
and Windows, so on Linux aarch64 (DGX Spark) the install fails and the endpoint returns 503. Other errors: 422 when COLMAP cannot register every view, and 504 after 180 s. On timeout the server kills the worker's whole process group before the next reconstruction can start (tested with real COLMAP on the Mac and on gc6, x86_64 Linux: with a 2 s limit the server returned 504 in 2.5 s and 3.9 s, and no worker was left. On gc6 the Notre-Dame pair gave 200 in 5.1 s, 1168 points, 0.34 px mean error). The photos stay local and the temporary reconstruction is
removed after the request. The response includes relative XYZ points, RGB colors, camera centers and
corner rays in the first camera frame, normalized first-view observations with relative Z, and mean
reprojection error in resized pixels. The viewer keeps points with reprojection error at most 2 px.

### Château de Sceaux example

Photos © 2012 Pierre Moulon, [openMVG Sceaux Castle](https://github.com/openMVG/ImageDataset_SceauxCastle).
The [openMVG image collection](https://github.com/openMVG/Image_datasets) lists this set under
[CC BY-NC 4.0](https://github.com/openMVG/Image_datasets/blob/master/LICENSE). Keep the example for
noncommercial use. The download and screenshots stay outside Git.

```bash
mkdir -p data
curl -fL https://codeload.github.com/openMVG/ImageDataset_SceauxCastle/zip/fde7f5faba555e3c54700477c304488613346a19 -o data/sceaux.zip
unzip -qn data/sceaux.zip -d data
# With ./server.py running, test 100_7102.JPG through 100_7108.JPG in Chrome.
uv run tests/landmark.py --sceaux
```

## GPU node (spark-c)

`spark-c` (ssh host `spark3` since 2026-12-13; DGX Spark, GB10, CUDA 13) serves the model and the app; open it through an SSH tunnel:

```bash
rsync -a --exclude .git --exclude data --exclude results --exclude .DS_Store --exclude .claude --exclude __pycache__ --exclude logs ./ spark3:GWorkspace/molmo3/
ssh spark3 'cd ~/GWorkspace/molmo3 && mkdir -p logs && tmux new-session -d -s molmo3 \
  "PATH=\$HOME/.local/bin:\$PATH HF_MODULES_CACHE=\$HOME/GWorkspace/molmo3/.hf_modules ./server.py 2>&1 | tee logs/server.log"'
ssh -N -L 8000:127.0.0.1:8000 spark3   # then open http://127.0.0.1:8000; smoke.sh and tests/e2e.py work unchanged
ssh spark3 tmux kill-session -t molmo3 # stop
```

`HF_MODULES_CACHE` is needed there because `~/.cache/huggingface/modules` belongs to root on that node.
To download the 4B weights (19.5 GB) ahead of the first 4B request, start once with `./server.py --model 4B`, wait for `loaded in`, and restart.
The server serves spark-c's copy of `static/`, so rsync again after every edit. spark-c has no ffmpeg; make test clips on the Mac.

## Mac or NVIDIA?

Either. The server picks CUDA, then Apple MPS, then CPU. On an M4 Max (128 GB) it runs in bf16 on MPS
(about 17 GB of weights in memory; the fp32 download is 35 GB). Short grounding answers take 2–8 s; a
caption takes about 13 s; one depth pass over an 8×8 grid takes about 67 s (≈12 tokens per point).
4B is about 10 GB in bf16 (19.5 GB download) and took 0.6–0.7 of the 8B time on spark-c. With both loaded: about 27 GB.
Both checkpoints passed the multi-view and video smoke tests on spark-c and gpu-c with CUDA.

Versions matter. `server.py` pins `transformers==5.5.3` and `torch 2.11` (the versions the card tested).
With transformers 5.26 the model loads but every answer decodes as `< 9 9 9 ...`, on MPS and CPU alike.
The script also sets uv `exclude-newer` to the 5.5.3 release date. Newer transitive packages (e.g. `kernels`)
break transformers 5.5.3 at import.

## Run

```bash
./server.py                 # uv installs the pinned deps; first run downloads the weights
open http://127.0.0.1:8000  # the app
./smoke.sh                  # single-image cases, rejected requests, multi-view, video -> results/*.json
tests/e2e.py                # drives the app in headless Chrome, asserts results, saves results/shots/
MODEL=4B ./smoke.sh; tests/e2e.py --model 4B   # the same on 4B -> results/4B/
```

Options: `--port`, `--host`, `--max-crops 24` (the card's eval setting; slower), `--model 8B|4B` (default `8B`).
`--model` is the model loaded at startup and the default for requests. The other one loads on the first request that
names it (under the global lock) and stays loaded. `MODELS` in `server.py` pins each repo to a commit (8B `c142d44…`,
4B `59552be…`), which also pins the remote model code that `trust_remote_code` runs. There is no `--revision` flag.

When testing over an SSH tunnel, use `tests/e2e.py --dense --skip-phone` to omit the private
kitchen photograph. The remaining default images are public or synthetic. A custom positional
image is still sent to the server.

## Dense depth sidecar (optional, Linux + NVIDIA)

Step-by-step setup, use, and before/after results: [`docs/DENSE_DEPTH.md`](docs/DENSE_DEPTH.md).

`moge_server.py` serves MoGe-3 L on port 8001; `server.py` forwards `POST /api/dense_depth` to it (`--moge-url`). It is a
separate uv script because MoGe-3 needs torch 2.14.1 and `server.py`'s pins must not move. Run it on another GPU of the same node:

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 HF_HOME=/opt/dlami/nvme/molmo3-hf ./moge_server.py   # gpu-c; first call ~10 s, then ~0.1 s
tests/e2e.py --dense            # also requires dense depth
tests/depth_eval.py --grid 6    # DIODE val: IDW vs MoGe vs MoGe scaled to Molmo3 -> results/depth-eval/
tests/depth_input_eval.py       # DIODE val: Molmo3 point depth with the MoGe map as a 2nd image -> results/depth-input-eval/
```

`tests/depth_input_eval.py` is an experiment, not an app feature. Molmo3's own depth-input layer is not in the released
weights, so the script draws the MoGe map as a picture (grey and colour) and sends it as Image 2. On 100 DIODE frames it
gave no clear gain over the image alone and equalled MoGe × s, so the app does not use it (`docs/LITERATURE.md` 7).
Both evaluators resume from `rows-<model>-grid<N>-<settings hash>.json`. The hash covers dataset path,
server and CLI inference settings. Use a new output directory if you change weights behind the same URL
or replace images in place. The main evaluator saves raw predictions under `predictions/` in that directory.
Append `--replay` to rescore them offline against the same local ground truth. Old rows lack raw maps.
Use `--chunk 8`, `16`, `24` or `36` to compare batches with the same grid. See
[the fusion experiments](docs/LITERATURE.md#9-fusion-review-and-offline-replay-2026-12-13) for the
guard, robust and weighted alternatives. None changes the app default.
Run `uv run tests/check_fusion.py` without a server and `uv run tests/preview.py` with the server for
deterministic regression checks.

`pointdit_server.py` (ports 8002/8003) serves PointDiT-L or -H, a DINOv3-based point-map model, with the same `POST /depth`
contract but **relative** depth (`"relative": true`: fit a·map + b, not one scale). It needs a `../pointdit` checkout with
the gated DINOv3 weights. It is an evaluation tool, not an app feature: with `tests/depth_eval.py --dense
moge=…,pditL=…,pditH=…` on 100 DIODE frames it tied MoGe × s indoors and was worse outdoors, on spark-c and gpu-b
(`docs/LITERATURE.md` 8, setup in `docs/DENSE_DEPTH.md` 11). Molmo3's scale, not the dense model, limits the result.

## Other GPU nodes

On the AWS nodes `gpu-a`/`gpu-b`/`gpu-c` (x86_64, RTX PRO 6000) start the server with `env -u LD_LIBRARY_PATH` (else `import torch` hangs at `cannot load symbol cublasLtGetVersion`) and `HF_HOME=/opt/dlami/nvme/molmo3-hf`. Smoke-test a second node through another port: `URL=http://127.0.0.1:8001/api/generate OUT=results/gpu-c ./smoke.sh`. `tests/bench_depth.py` measures the depth grid batched and on several GPUs (no server needed). Steps and results: `docs/index.html` 4.5 and 7.4.

## API

Optional `chunk` on `POST /api/generate`: split more points than this into equal chunks (at most 32) and run them as one batch; the answer merges them and has `chunks`. The app sends depth grids (2 to 32) with `chunk=36`: 144 points in one conversation returned no depths on a photo.

`GET /api/progress`: `{"tokens", "max_new_tokens"}` of the running (or last) generation; it does not wait for the lock. The app sends a unique `request_id` form field and polls with the same query parameter. The server retains the latest 32 named counters. Missing IDs return zero counts.

`POST /api/generate` (multipart): `image` (repeat it for 1–7 images, in order), `prompt`, optional `model` (`8B` or `4B`),
optional `points` (JSON list of `{x_norm, y_norm, mm_ix?, time?}`, rendered as a point tag at `{points}` in the prompt;
`mm_ix` is the image index from 0, `time` the video time in seconds), optional `times` (JSON list of seconds: the images
are then the frames of one video, same size, at most 128), optional `hfov`/`vfov` (degrees, the camera of the first
image, used to lift 3D boxes), `max_new_tokens`. It returns the `processor.decode` document (`text`, `multi_modal`) plus
`model`, `prompt`, `image_size`, `seconds`, `new_tokens`. Coordinates carry `mm_ix`; video answers are `video_points` /
`video_tracks` elements with `time` (and `object_id`). Each segmentation element
also has `mask_png` (data URLs). The server decodes `<dopoints>` tags into `dopoints` elements
(`coordinates`, `motion_codes`; renamed to `<points>` and decoded by the processor), because the model's processor leaves them undecoded in the text.

## App

- Upload an image. Pick a task (caption, QA, point, count, segment, object depth, object normals, 3D boxes,
  camera FoV, depth/normals at clicked points, affordance, DoPoints, spatial QA). The prompt is editable.
- **Trajectory.** Describe the action on one image. Optionally click its start and destination. The app preserves the returned waypoint order, checks clicked endpoints, and reports unusable model answers in the status line.
- **DoPoints.** Numbered anchors identify each step. A magenta 3D arrow shows a valid predicted motion direction.
- **Depth.** Grid cells with invalid or missing depth remain holes in the surface and have no estimated distance.
- **Model.** The "Model" list picks 8B or 4B per request; the status line names the model that answered. Switching
  resets nothing (FoV, depth and the last answer stay), so run "Detect depth" again to get the other model's depth.
- **Seven-view accuracy.** Both checkpoints accepted seven images on spark-c. On repeated or similar views, a numbered answer line can point into a different image. The overlay follows the decoded image index.
- **Several views.** Choose 2–7 images together. A view list appears above the preview. Image 1 owns the 3D scene,
  FoV and depth; the other images show in the 2D view only. "Multi-view point": click a point in image 1, and the model
  marks it in every image where it is visible (`Track this point from Image 1 through all {n} images: {points}`).
- **Video.** Choose one video the browser can play. The browser samples it at 2 frames/s (up to the frame limit,
  default 32, max 128, 640 px wide) and sends the frames with their times; the server needs no video library.
  The view list becomes a frame list. "Video: track" draws one path per object on every frame and a dot on the
  frame it belongs to. A video has no 3D scene and no masks.
- **Distance labels.** Each grounded point on the image shows its distance in meters: the model's own depth
  (`0.95 m`), the z of a 3D box center, or else an estimate from the depth surface (`~0.61 m`, image 1 only).
  It is depth along the camera axis, not the straight-line distance.
- **Detect depth.** Molmo3 gives metric depth at points, not as a dense map. The app asks for the camera FoV,
  then for the depth at an N×N grid (2–32; generation time depends on the GPU and batch size). It interpolates the samples into a textured surface.
- **Dense surface.** When `moge_server.py` runs, "Detect depth" shows a provisional MoGe-3 L surface while Molmo3 runs, caches the raw map for image 1 and scales it by one factor, the median of Molmo3 depth / MoGe depth at the grid points. The mesh, the splats and the `~` distance labels then use the scaled map. In the splats, object edges become gaps (the depth-break cut); the mesh still bridges them with long triangles. Grid cells where Molmo3 gave no depth stay holes. Without the sidecar the app falls back to IDW, and the answer text says which surface is shown. On 100 DIODE frames this raised δ1 from 0.61 (IDW) to 0.68; outdoors Molmo3's scale is sometimes 2–3× off ([results](docs/LITERATURE.md#6-result-of-step-1-diode-eval-2026-12-08)).
- **Splats.** After "Detect depth", "Splats" redraws the depth surface as Gaussian splats (Spark): one flat splat per sample of image 1 (384 samples on the longer side), placed at the interpolated depth, oriented to the surface and coloured from the photo. Splats on a steep ramp along the view ray (stretched more than 5 times, which is how IDW smooths an object edge) are cut, so edges show a gap instead of a rubber sheet. "Mesh" switches back. The splats show Molmo3's coarse depth grid in another form; they add no 3D detail.
- **Scene.** It shows the camera at the origin, the frustum from the FoV, the image plane inside the frustum,
  a yellow ray from the camera to each grounded point, normal arrows, 3D boxes, and paths.
  Masks are drawn on the texture.
- **2D / 3D.** "2D image" shows the photo with points, masks, paths and the 3D boxes projected onto it, as in the blog figures.
  "3D scene" switches back.
- **Views.** "Camera view" puts you at the model camera with its FoV, so the scene lines up with the photo.
  Drag to orbit the scene from there. "Overview" shows the camera and frustum from outside.

Not built: multi-turn chat. Not tested: more than 8 video frames, and 4B / multi-view / video on MPS.

## Known model behavior

- The model gives different FoVs for one image depending on the task. On sk_coffee.png it gave 38.9° for the FoV prompt
  and 55.2° for its own camera in the 3D box answer. The app keeps the first known FoV for the whole scene and passes
  it into the box prompt. With 38.9° the cup box sits at 1.8 m, but the depth samples put the cup at about 1 m.
- Once the scene has a FoV, the FoV task shows its new estimate in the answer without changing the scene camera.
- "Camera view" matching the photo proves only that the projection math is consistent. It does not prove the FoV is right.
