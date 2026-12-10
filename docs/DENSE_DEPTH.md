# Dense depth and splats: setup, use, before and after

Last updated: 2026-12-10. Sections 1–10 come from recorded runs on `gpu-c` (RTX PRO 6000, Molmo3-8B). Section 11 (PointDiT, a DINOv3-based alternative to MoGe, not adopted) comes from runs on spark-c (DGX Spark) and gpu-b (RTX PRO 6000). Background and the literature: [LITERATURE.md](LITERATURE.md).

## 1. What it does

Molmo3 gives metric depth only at the points of a grid (N×N). The app used to fill the rest of the image by IDW (inverse distance weighting). IDW has no edges, so an object and the surface behind it join into one smooth "rubber sheet".

With the dense depth server, "Detect depth" does three things:

1. It asks Molmo3 for the depth at the N×N grid, as before.
2. At the same time, it asks MoGe-3 L (a dense monocular depth model) for a depth map of the full image.
3. It multiplies the MoGe map by one scale factor s, the median of (Molmo3 depth / MoGe depth) at the grid points.

The mesh, the splats and the `~` distance labels then use the scaled map. MoGe gives the shape and the edges. Molmo3 gives the metric scale.

```text
image ──► Molmo3 (server.py, port 8000) ──► depth at N×N points ─┐
      └─► MoGe-3 L (moge_server.py, port 8001) ──► dense map ────┴─► map × s ──► mesh, splats, labels
```

## 2. Requirements

| Item | Requirement |
| --- | --- |
| `server.py` | As before (Molmo3, any of CUDA, MPS, CPU). |
| `moge_server.py` | Linux and an NVIDIA GPU (MoGe-3 needs Triton). Tested on gpu-c only. It downloads 1.4 GB of weights on the first start. |
| Versions | `moge_server.py` has its own pins: torch 2.14.1 and MoGe commit `74fbce0`. Do not add MoGe to `server.py`: its pins (torch 2.11, transformers 5.5.3) must not change. |

The dense depth server is optional. Without it, the app uses IDW and works as before.

## 3. Start the servers

Do these steps on a GPU node (the example is gpu-c). Use two GPUs: one for Molmo3, one for MoGe.

1. Copy the project to the node:
   ```bash
   rsync -a --exclude .git --exclude results --exclude logs --exclude .DS_Store --exclude .claude ./ gpu-c:molmo3/
   ```
2. Start the dense depth server on GPU 1:
   ```bash
   ssh gpu-c 'cd ~/molmo3 && mkdir -p logs && tmux new -d -s moge \
     "env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PATH=\$HOME/.local/bin:\$PATH HF_HOME=/opt/dlami/nvme/molmo3-hf ./moge_server.py > logs/moge.log 2>&1"'
   ```
3. Start the Molmo3 server on GPU 0:
   ```bash
   ssh gpu-c 'cd ~/molmo3 && tmux new -d -s molmo3 \
     "env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PATH=\$HOME/.local/bin:\$PATH HF_HOME=/opt/dlami/nvme/molmo3-hf ./server.py > logs/server.log 2>&1"'
   ```
4. Wait for `Uvicorn running` in both logs (`logs/moge.log`, `logs/server.log`).
5. Check the dense depth endpoint through `server.py`:
   ```bash
   ssh gpu-c 'cd ~/molmo3 && curl -s -F image=@test-images/sk_coffee.png http://127.0.0.1:8000/api/dense_depth | head -c 80'
   ```
   The first call takes about 10 s (kernel compile). Then each call takes about 0.1 s.
6. On the workstation, start the tunnel:
   ```bash
   ssh -N -L 8000:127.0.0.1:8000 gpu-c
   ```
7. Open http://127.0.0.1:8000.

If `moge_server.py` runs on another host or port, start `server.py` with `--moge-url http://HOST:PORT`.

## 4. Use it in the app

1. Upload one image.
2. Set "Depth grid" (N). With dense depth, the grid only sets the scale factor and the holes; the shape comes from MoGe. The evaluation used 6.
3. Click "Detect depth".
4. Read the last line of the answer text. It tells you which surface is shown (see 6.1).
5. Click "Overview" and drag to orbit. Click "Splats" to show the surface as Gaussian splats, and "Mesh" to go back.

Grid cells where Molmo3 gave no depth stay holes. Pixels that MoGe masks (for example sky) are also holes.

## 5. Before and after

"Before" is IDW between the Molmo3 points (no dense depth server). "After" is the MoGe map × s. Each pair has the same image, grid and view.

### 5.1 Coffee cup, splats (16×16 grid)

| Before: IDW | After: dense depth × s |
| --- | --- |
| <img src="images/dense-coffee-splats-before.jpg" width="400" alt="IDW splats: the cup and the table form one bumpy sheet, broken into patches by the depth-break cut."> | <img src="images/dense-coffee-splats-after.jpg" width="400" alt="Dense splats: the cup and saucer stand on the table, with a clean gap behind the cup where it hides the table."> |

Before, the cup and the table are one sheet, and the depth-break cut punches holes in the bumps between the grid points. After, the cup stands on the saucer, and the gap behind the cup is the part of the table that the cup hides.

### 5.2 Coffee cup, mesh (16×16 grid)

| Before: IDW | After: dense depth × s |
| --- | --- |
| <img src="images/dense-coffee-mesh-before.jpg" width="400" alt="IDW mesh: the cup rim is smeared back to the table in white streaks."> | <img src="images/dense-coffee-mesh-after.jpg" width="400" alt="Dense mesh: the cup has its real shape, but long triangles still join the cup rim to the table."> |

The mesh gets the cup's real shape, but it still joins the cup to the table with long triangles. The mesh has no depth-break cut; only the splats do.

### 5.3 Phone photo, splats (32×32 grid, the largest)

| Before: IDW | After: dense depth × s |
| --- | --- |
| <img src="images/dense-phone-splats-before.jpg" width="400" alt="IDW splats of the kitchen counter: wavy ribbons, the toaster and the paper towel holder are not recognizable."> | <img src="images/dense-phone-splats-after.jpg" width="400" alt="Dense splats: a flat counter, a flat back wall, and the toaster, plate, jar and paper towel holder as separate shapes."> |

Before, the counter and the wall are wavy ribbons. After, the counter and the wall are flat, and the toaster, the plate, the jar and the paper towel holder are separate shapes.

### 5.4 Measured values

| Image | Grid | Surface | Splats shown | Cut at depth breaks | Molmo3 time |
| --- | --- | --- | --- | --- | --- |
| `sk_coffee.png` | 6×6 | IDW | 85,491 | 12,813 (13%) | 10.6 s |
| `sk_coffee.png` | 6×6 | dense × 0.91 | 92,872 | 5,432 (5.5%) | 10.5 s |
| `sk_coffee.png` | 16×16 | IDW | 79,825 | 18,479 (19%) | 10.6 s |
| `sk_coffee.png` | 16×16 | dense | 92,872 | 5,432 (5.5%) | 10.6 s |
| `toast_bread_jam_wine.jpeg` | 32×32 | IDW | 99,273 | 10,887 (9.9%) | 36.3 s |
| `toast_bread_jam_wine.jpeg` | 32×32 | dense | 105,815 | 4,345 (3.9%) | 35.6 s |

The dense map takes about 0.1 s and runs while Molmo3 generates, so "Detect depth" takes the same time. With dense depth, the cut count does not depend on the grid: the cut tests the splat's angle to the view ray, and one scale factor does not change angles.

### 5.5 Street photo: find the trash cans and their distance

Photo: [`test-images/trash_cans.jpeg`](../test-images/trash_cans.jpeg) (3024×4032, portrait; house numbers and licence plates blurred, metadata removed). Run on gpu-c with 8B and the dense depth server.

1. Upload `trash_cans.jpeg`.
2. Set **Depth grid** to 16 and click **Detect depth**.
3. Select **3D bounding boxes**, enter `trash cans`, and click **Run task**.
4. Select **Depth of object (3D points)**, keep `trash cans`, and click **Run task**.
5. Click **2D image** to see the boxes on the photo. Click **Overview**, then **Splats**, to see them in 3D.

Answer text after step 2:

```text
FoV 52.2° × 66.3° (<camera hfov=52.20 vfov=66.30/>)
160/256 depth samples, 4.29–38.23 m
Surface: MoGe-3 L dense depth × 1.05 (scaled to the samples)
```

The 96 points without a depth are mostly sky. MoGe and Molmo3 almost agree on the scale here (× 1.05).

Answer text after step 3:

```text
camera: hfov 52.2°, vfov 66.3°
box trash cans: center -0.39, -0.97, -9.86 m, size 0.73×1.23×0.75 m
box trash cans: center 0.23, -1.09, -9.66 m, size 0.69×1.13×0.70 m
```

| Can | Box distance | Point distance (step 4) | Size (w × h × d) |
| --- | --- | --- | --- |
| Blue (left) | 9.86 m | 10.05 m | 0.73 × 1.23 × 0.75 m |
| Brown (right) | 9.66 m | 9.93 m | 0.69 × 1.13 × 0.70 m |

| Boxes on the photo | Close-up | 3D splats (Overview) |
| --- | --- | --- |
| <img src="images/trash-boxes-2d.jpg" width="220" alt="The street photo with two orange 3D boxes around the blue and the brown trash can at the kerb, labelled 9.86 m and 9.66 m."> | <img src="images/trash-boxes-zoom.jpg" width="260" alt="Close-up: each can inside its own orange box with a centre dot and its distance."> | <img src="images/trash-splats.jpg" width="300" alt="3D splat view: the road in front, the two boxes at about 10 m, houses and cars behind; the sky is removed."> |

- Both cans are found, each with its own box.
- The sizes fit standard wheeled carts (about 1.1–1.2 m tall). The blue box is taller; its lid is open.
- The box gives the depth of the can's centre, the point gives a spot on its surface, so they differ by about 0.2–0.3 m.
- There is no ground truth for this photo, so the 10 m is not checked.
- A run on the unblurred original (since deleted) gave the same distances (9.86 m and 9.68 m); the blur changed the brown box by 0.02 m.

## 6. Sample outputs

### 6.1 Answer text after "Detect depth" (`sk_coffee.png`, 6×6)

Before (no dense depth server):

```text
FoV 38.9° × 26.5° (<camera hfov=38.93 vfov=26.48/>)
36/36 depth samples, 0.51–1.33 m
Surface: IDW between the samples (dense depth: dense depth server not reachable at http://127.0.0.1:8001 (URLError))
```

After:

```text
FoV 38.9° × 26.5° (<camera hfov=38.93 vfov=26.48/>)
36/36 depth samples, 0.51–1.33 m
Surface: MoGe-3 L dense depth × 0.91 (scaled to the samples)
```

### 6.2 `POST /api/dense_depth`

Request: one form field `image`. MoGe estimates the field of view (`hfov` in the answer).

```json
{"w": 384, "h": 256, "hfov": 60.3, "depth": "<base64: 384 × 256 float16, row-major, metres along the camera axis, 0 = no depth>"}
```

When `moge_server.py` is not running, the answer is still HTTP 200, so the browser logs no error:

```json
{"error": "dense depth server not reachable at http://127.0.0.1:8001 (URLError)"}
```

A bad image gives HTTP 400. An image over 25 MP gives HTTP 413, the same limit as `/api/generate`.

### 6.3 Evaluation run (`tests/depth_eval.py`)

```text
  1/100 indoor  pts 36/36  11.7s  δ1: idw 0.88 moge 0.07 moge_s 0.93 oracle 0.96
  3/100 indoor  pts 36/36  10.7s  δ1: idw 0.93 moge 0.04 moge_s 0.96 oracle 0.97
 90/100 outdoor pts 36/36  11.0s  δ1: idw 0.85 moge 0.70 moge_s 0.98 oracle 0.92
```

The summary (`results/depth-eval/summary-grid6.json`, all 100 frames):

| Surface | δ1 | AbsRel | Fail (δ1 < 0.5) |
| --- | --- | --- | --- |
| IDW (before) | 0.609 | 0.501 | 32% |
| MoGe-3 L alone | 0.527 | 0.296 | 48% |
| MoGe-3 L × s (after) | 0.676 | 0.414 | 30% |
| Oracle scale | 0.841 | 0.186 | 11% |

δ1 is the share of pixels within ×1.25 of the true depth. Indoor and outdoor results: [LITERATURE.md, section 6](LITERATURE.md#6-result-of-step-1-diode-eval-2026-12-08).

## 7. Run the evaluation

The evaluation compares the surfaces against DIODE val (dense laser depth).

1. Put DIODE val frames on the GPU node (`*_depth.npy`, `*_depth_mask.npy` and `.png` side by side, any subset). On gpu-c a seeded subset of 50 indoor and 50 outdoor frames is at `/opt/dlami/nvme/diode`.
2. Start both servers (section 3).
3. Run on the node:
   ```bash
   tests/depth_eval.py --grid 6 --data /opt/dlami/nvme/diode
   ```
4. Read `results/depth-eval/rows-grid6.json` (one row per frame) and `summary-grid6.json`.

To compare several dense sidecars on the same Molmo3 points, name them with `--dense` (each is queried directly with
`POST /depth`, not through `server.py`) and use a new `--out` folder:

```bash
tests/depth_eval.py --grid 6 --data /opt/dlami/nvme/diode \
  --dense moge=http://127.0.0.1:8001,pditL=http://127.0.0.1:8002,pditH=http://127.0.0.1:8003 \
  --out results/depth-eval-pointdit
```

For each map NAME the rows are `NAME` (metric maps only), `NAME_s` (one scale from the Molmo3 points, as the app),
`NAME_ab` (robust affine fit a·map + b to the Molmo3 points), `NAME_oracle_s` and `NAME_oracle_ab` (fits to the ground
truth). The old row name `oracle` (in `results/depth-eval/`) is now `moge_oracle_s`. A frame is scored on the pixels that
every map covers.

It takes about 11 s per frame (the Molmo3 requests). A rerun skips the frames already in `rows-grid6.json`.

## 8. Tests

```bash
tests/e2e.py            # passes with or without the dense depth server
tests/e2e.py --dense    # also fails if there is no dense depth
```

## 9. Limits

- Outdoors, Molmo3 sometimes gives a scale 2 to 3 times too large (far scenes). The one factor then makes the whole map too far. On average error outdoors, MoGe alone is better (AbsRel 0.371 against 0.642).
- The mesh still joins objects to the background with long triangles. Use "Splats" to see the edges.
- `moge_server.py` was tested on gpu-c, gpu-b and spark-c, not on the Mac. On spark-c `~/.triton/cache` is owned by root, so start it with `TRITON_CACHE_DIR=$HOME/GWorkspace/molmo3/.triton_cache` (otherwise every request fails with HTTP 500, `PermissionError`).
- One stray far patch shows at the top right of the coffee image (5.2). It is not explained.

## 10. Stop

1. Press Ctrl-C in the tunnel terminal.
2. Stop both servers:
   ```bash
   ssh gpu-c 'tmux kill-session -t moge; tmux kill-session -t molmo3'
   ```

## 11. PointDiT sidecar (evaluation only, not used by the app)

`pointdit_server.py` serves [PointDiT](https://github.com/google-research/pointdit) (ICML 2026, a DINOv3-based point-map model)
with the same `POST /depth` contract as `moge_server.py`. It was built to test whether a DINOv3 encoder gives a better
dense map than MoGe-3 (DINOv2). It does not: tie indoors, worse outdoors, the same on two machines. The app keeps MoGe-3 L
× s. Full results: [LITERATURE.md, section 8](LITERATURE.md#8-result-pointdit-dinov3-as-the-dense-model-2026-12-10).

### 11.1 How it differs from `moge_server.py`

| | `moge_server.py` | `pointdit_server.py` |
| --- | --- | --- |
| Model | MoGe-3 L (DINOv2), fp16 | PointDiT-L/16 or PointDiT-H/16 (DINOv3), bf16, 3 Euler steps |
| Depth | metric (m) | **relative**: true depth = a·depth + b, a and b unknown (`"relative": true`) |
| FoV | `hfov` in degrees | `hfov: null` |
| Answer extras | — | `"model": "PointDiT-L"` or `"PointDiT-H"` |
| Port | 8001 | 8002 by default (8003 for H in the runs here) |
| Weights | downloaded on first start (1.4 GB) | gated DINOv3 weights, fetched by hand (11.2) |
| GPU memory serving | 1.6–2.0 GB | 3.2–3.5 GB (L), 7.4–7.7 GB (H) |
| Warm request, spark-c / gpu-b | 0.41–0.43 s / 0.12–0.14 s | L 0.17 s / 0.10 s, H 0.36 s / 0.12–0.13 s |

The app (`static/app.js`) fits one scale factor and shows the label "MoGe-3 L". It cannot use a relative map as it is:
it would need an affine fit and a label from `model`. That change was not made, because the gate failed.

### 11.2 Requirements

1. A PointDiT checkout next to this project (`../pointdit`, or set `POINTDIT_DIR`), on branch `fix/wild-images-exif` of the fork https://github.com/mraad/pointdit
   (without it, phone photos with an EXIF rotation are predicted sideways). It is read only.
2. The DINOv3 code in `../pointdit/third_party/dinov3` (`git clone https://github.com/facebookresearch/dinov3.git`).
3. In `../pointdit/pretrained/`: `pointditl-512-mixdata-nodinov3-240c1a4f.pth` and/or
   `pointdith-512-mixdata-nodinov3-cb01dd3b.pth` (Hugging Face `haofeixu/pointdit`).
4. In `../pointdit/pretrained/dinov3/` (or `DINOV3_WEIGHTS_DIR`): the DINOv3 weights under their exact upstream names,
   `dinov3_vitl16_pretrain_lvd1689m-*.pth` (L) and `dinov3_vith16plus_pretrain_lvd1689m-*.pth` (H). They are gated: ask
   Meta for access; the signed download links in the e-mail expire. The DINOv3 License forbids redistribution, so never
   copy them into this repository or any published place.
5. Linux and an NVIDIA GPU. `uv` resolves its own environment (torch 2.14.1, PointDiT's requirements) on the first start.

On spark-c the checkout is `~/GWorkspace/pointdit`; on gpu-b its `pretrained/` is a link to `/opt/dlami/nvme/pointdit-pretrained`.

### 11.3 Start and check

1. Check that the sidecar gives the same result as PointDiT's own demo (run `bash scripts/demo_l_512.sh` in the
   PointDiT checkout first, on the same GPU model):
   ```bash
   ./pointdit_server.py --variant L --check \
     ../pointdit/generation/pretrained-pointditl-512-mixdata-nodinov3-240c1a4f/demo/sample_pointcloud.ply \
     ../pointdit/assets/demo/sample.png
   ```
   It prints `check: N points, max |dz| 0.00e+00 …` and `CHECK_OK`. A count mismatch means the .ply came from another GPU
   model (bf16 moves a few pixels across the sky and edge masks).
2. Start the servers (gc nodes: add `env -u LD_LIBRARY_PATH`, else `import torch` hangs):
   ```bash
   CUDA_VISIBLE_DEVICES=1 ./pointdit_server.py --variant L --port 8002 > logs/pointdit_L.log 2>&1
   CUDA_VISIBLE_DEVICES=1 ./pointdit_server.py --variant H --port 8003 > logs/pointdit_H.log 2>&1
   ```
3. Wait for `Uvicorn running`, then test:
   ```bash
   curl -s --data-binary @test-images/toast_bread_jam_wine.jpeg -H "Content-Type: application/octet-stream" \
     http://127.0.0.1:8002/depth | head -c 120
   ```
   The first request takes about 2 s; then about 0.1–0.4 s (11.1).
4. Run the comparison with `--dense` (section 7).

### 11.4 Notes

- The sidecar sets `torch.backends.cudnn.benchmark = True`, as PointDiT's `main.py`. Without it, the result on the RTX PRO
  6000 differed from PointDiT's demo by about 50 mask pixels.
- Sky is 0 by PointDiT's own rule (norm of the raw output > 2.9). It misses some sky (most of the sky in a street photo), so
  outdoor maps can have sky at mid-depth.
- The sidecar does not drop depth-edge "flying points" (PointDiT's .ply export does). MoGe's map does not either.
- A one-shot PointDiT run (model load included) peaked at 24 GB (L) and 55 GB (H) of host memory on a DGX Spark.
