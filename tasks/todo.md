# Molmo3 local server + Three.js app

- [x] Review model card: runs on Mac (MPS, bf16 ~17 GB of 128 GB), no CUDA-only code, sdpa attention
- [x] Download weights (35 GB fp32) to HF cache
- [x] `server.py`: FastAPI, one `/api/generate` endpoint (image, prompt, input points, known FoV) + serves `static/`
- [x] `static/`: vanilla JS + Three.js app: upload, presets for every image task, depth from point grid,
      camera marker + frustum + image plane + rays + 3D boxes + normals + masks, orbit / camera-POV view
- [x] `smoke.sh`: run 11 API cases on `test-images/sk_coffee.png` against the live server, save JSON
- [x] Verify in browser (screenshot)
- [x] `docs/index.html`: STE100 documentation

## 2026-12-07: blog reference, 2D/3D view, spark-c GPU

- [x] spark-c: check SSH, GPU, arch, uv, disk, free memory
- [x] spark-c: copy project (rsync), run `./server.py` in tmux with log file, CUDA bf16; fix only what breaks on CUDA/aarch64
- [x] Reach it from the Mac through an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 spark-c`); server stays on 127.0.0.1
- [x] App: main-view toggle "2D image" / "3D scene"; 2D shows the photo with overlays (points, masks, paths, boxes) as in the blog figures
- [x] `tests/e2e.py`: cover the 2D view; run `smoke.sh` + e2e through the tunnel; new timings on the GPU
- [x] Docs: blog reference (sizes, capabilities, links, Ai2's benchmark claims marked as theirs), 2D/3D view, spark-c setup + GPU timings
- [x] Stop the spark-c tmux job and tunnel when done (or say what is left running)

## 2026-12-07: 4B/8B choice, multi-view, video, distance labels

Blog videos (5 Mux clips) are walkthroughs of Ai2's explainer. The only capability shown that the app lacked
was multi-view pointing (photo + other views of the same scene). No clip shows video input; video was added anyway.

- [x] server.py: `MODELS = {"8B": (repo, c142d44…), "4B": (repo, 59552be…)}`; `--model 8B|4B` (drops `--revision`);
      lazy-load the other model on first use under the global lock; `model` form field (allowlist key, 400 otherwise); `model` in the answer
- [x] app: `#model` select (8B/4B); status shows the answering model
- [x] server.py: `image` accepts 1–5 files; points take `mm_ix`; one `{"type":"image"}` per file; decode with all images
- [x] app: multi-file upload, view selector, marks per image (`mm_ix`), image 1 owns the 3D scene, others 2D;
      preset "Track this point from Image 1 through all {n} images: {points}"
- [x] video: `times` form field (frames as images, ≤128, one size), `{"type":"video"}`; browser samples frames at 2 fps
      (default ≤32), frame selector, `video_tracks` paths and `video_points` dots, nothing in 3D; presets "Video: track" / "Video: describe"
- [x] distance labels on the image: model depth, box center z, else `~` estimate from the depth surface (image 1)
- [x] smoke.sh: `MODEL=` switch, 4 bad requests (400), multi-view case on the stereo pair (same row, x shift check), video case
- [x] e2e.py: `--model`, distance labels, 6-image refusal, multi-view step, video step (`test-images/coffee_pan.mp4`) + screenshots
- [x] docs/README/CLAUDE.md: model table, blog clip table, multi-view and video procedures, distance labels, 4B timings
- [x] spark-c: pre-download 4B, run smoke + e2e on both models, record timings, stop tmux + tunnel
- [ ] not done: 4B / multi-view / video on MPS (M4 Max); videos longer than 8 frames

## 2026-12-07: Codex adversarial review fixes

- [x] server.py: count, byte and pixel limits checked from file sizes and headers before decoding (400/413); pixels decoded under the lock
- [x] app.js: an empty depth answer keeps the previous depth; "Detect depth" sends both requests to the model chosen at click time
- [x] smoke.sh: temp file + validate + atomic mv; new 6-image (400) and 36 MP header (413) cases
- [x] e2e.py: mocked empty depth answer keeps the samples
- [x] Verified on spark-c: smoke (8B), e2e (8B, 4B) pass; server and tunnel stopped

## 2026-12-07: /simplify pass

- [x] app.js: one `in3d` rule, `addOrdered` for all ordered paths, `intInput` reads limits from index.html, `fail()` for user errors (not console errors), masks tinted at preview size and decoded in parallel, texture uploaded only while the 3D scene shows, no stored `surfaceMat`, box sign pattern written out
- [x] server.py: one media count, one decoded copy per request (two while a video is stacked), boolean mask without int64 temporary
- [x] e2e.py: ROOT path, `click_at`, no console-error workarounds; smoke + e2e (8B, 4B) pass on spark-c

## 2026-12-07: depth progress bar

- [x] server.py: `Progress` streamer counts new tokens; `GET /api/progress` (no lock)
- [x] app: `<progress id="depthBar">` under the status; `showProgress` polls each 0.5 s, 12 tokens per depth point, matched by `max_new_tokens`
- [x] smoke.sh: progress equals the depth grid's `new_tokens`; e2e.py: bar fills to >= 0.5 and hides
- [x] Verified on spark-c: smoke + e2e on 8B and 4B pass; docs, README, CLAUDE.md, user guide updated

## 2026-12-07: batch / multi-GPU benchmark, gpu-c smoke test

- [x] tests/bench_depth.py: depth grid as 1 request, batched chunks, chunks over G GPUs (spark-c, gpu-a)
- [x] smoke.sh: `OUT` override, so another node's results go to their own folder
- [x] gpu-c: server with `env -u LD_LIBRARY_PATH`, smoke 8B + 4B pass -> results/gpu-c/; server and tunnel stopped
- [x] docs/index.html 3, 4.5, 6.8, 7.1, 7.4, 8, 9, 10.1; README; CLAUDE.md

## 2026-12-07: batched depth chunks, grid up to 16x16

- [x] server.py: `chunk` form field splits points into equal chunks (max 16), one batched generate, merged answer with `chunks`
- [x] app: depth grid sent with `chunk=36`, reads all `points_3d` elements; progress per chunk; grid max 32 (MAX_CHUNKS 32)
- [x] smoke.sh: 12x12 chunked case (>= 108/144), `chunk=-1` 400; smoke 8B+4B and e2e 8B+4B pass on gpu-c; earlier answers unchanged
- [x] Street photo: 12x12 108/144 in 12.0 s, 16x16 160/256 in 11.5 s (gpu-c); docs, README, CLAUDE.md, user guide

## 2026-12-08: dense depth scaled by Molmo3 (docs/LITERATURE.md items 1 and 2), branch `dense-depth`

- [x] docs/LITERATURE.md: literature review + next steps; README links it
- [x] `moge_server.py`: separate uv script (Apollo's proven pins: torch 2.14.1, MoGe commit 74fbce0), MoGe-3 L fp16,
      `POST /depth` -> float16 metric depth + mask at ~384 px on the longer side, + FoV; own port (8001). server.py pins untouched
- [x] `server.py`: forward `POST /api/dense_depth` to the sidecar (400/503 when it is not running)
- [x] `tests/depth_eval.py`: seeded DIODE val subset (~100 frames, half indoor / half outdoor, copied from spark-a);
      per frame: Molmo3 6x6 (+ FoV) via /api/generate, MoGe via /api/dense_depth; score on DIODE-valid ∩ MoGe-valid pixels:
      Molmo3 + IDW (exact port of app.js, checked against one browser value), MoGe alone, MoGe x s (s = median Molmo3/MoGe
      at valid grid points), oracle GT-median rescale; AbsRel + δ1, indoor/outdoor; Molmo3 coverage (-1 depths) separately
- [x] Run on gpu-c (both models, tmux + logs), save results/depth-eval/, write the result into docs/LITERATURE.md (keep it if it is bad for us)
- [x] App, only if MoGe x s beats IDW: after "Detect depth" fetch the dense map; `interpolateDepth` samples it bilinearly x s,
      `hasDepthCell` uses the MoGe mask; IDW stays the fallback; s recomputed when depth samples change
- [x] e2e: dense depth step; recheck the 16x16 splat overview + cut %; maximum input: 10 MP street photo and phone photo
- [x] Docs (README, CLAUDE.md, docs/index.html), stop gpu-c tmux jobs and tunnels

## 2026-12-10: PointDiT (DINOv3) as a dense-depth sidecar (approved 2026-12-10; closed 2026-12-10: gate failed, not adopted)
Molmo3's encoder is SigLIP2, so DINOv3 enters only through the dense-depth sidecar. PointDiT-L-512 (DINOv3 ViT-L) runs on spark-b
(`~/GWorkspace/pointdit`, torch 2.14.1+cu130; one-shot runs incl. model load: L 9.7 s / 24 GB peak, H 16.1 s / 55 GB peak). Its output is a zero-centred,
mean-distance-normalised point map: depth up to an unknown scale AND offset, so the app's single `s` may not be enough.
Facts from the street-photo run: ~660k sky pixels remain at mid-depth. `--remove_sky` is ON by default (norm of the raw output
> 2.9); the model just did not place that sky past the threshold. The demo .ply also drops depth-edge "flying points".

Setup (spark-c)
- [x] Sibling checkout `~/GWorkspace/pointdit` at branch `fix/wild-images-exif` (cb65cb9: EXIF orientation; without it phone
      photos come out sideways), rsync from the Mac, read-only for molmo3, `third_party/dinov3` clone, PointDiT-L
      + H checkpoints and DINOv3 ViT-L / ViT-H+ weights copied from spark-b. Weights never enter the molmo3 repo (DINOv3 License).
Sidecar
- [x] `pointdit_server.py` (uv script, own pins like `moge_server.py`: torch 2.14.1 + PointDiT requirements), port 8002, same contract
      `POST /depth` -> `{w, h, hfov, depth}` plus `model: "PointDiT-L"` and `relative: true`. Loads PointDiT from `POINTDIT_DIR`
      (default `../pointdit`), EMA-1 weights, 3 Euler steps from zeros (deterministic), PointDiT's own wild-image preprocessing.
- [x] Sky and invalid pixels -> 0 with PointDiT's own sky rule (norm > 2.9). The .ply export also drops flying points (on the
      zero-centred z); the sidecar does not, like MoGe's mask.
- [x] Depth = +z (the raw output is OpenCV: y down, z forward; only the .ply export flips y and z), shifted to stay > 0 over
      valid pixels, so `0 = no depth` and `hasDepthCell` keep working.
- [x] Regression proof (`./pointdit_server.py --check PLY IMAGE`): on spark-c the sidecar's z on `assets/demo/sample.png` equals
      the demo's .ply exactly for L (216,687 points) and H (216,438 points), max |dz| 0.
- [x] Warm latency per image on spark-c (median of 5, 3 MP kitchen photo / 1024x768 DIODE frame): MoGe-3 L 0.43 / 0.41 s,
      PointDiT-L 0.17 / 0.17 s, PointDiT-H 0.36 / 0.36 s. MoGe needed `TRITON_CACHE_DIR` (spark-c's ~/.triton/cache is root-owned).
Eval gate (before any app change)
- [x] `tests/depth_eval.py --dense name=url,...`: new rows on identical frames and grids: `pdit_s` (one median scale), `pdit_ab` (robust a*d + b fit
      to the Molmo3 samples), `pdit_oracle` (affine fit to ground truth), for PointDiT-L and PointDiT-H (H only if its time per image is acceptable). Keep the MoGe rows (plus `moge_ab`). DIODE 50+50 subset (the same 100 frames as results/depth-eval) copied from spark-a to spark-c
      (`~/data/diode`).
- [x] Run it on spark-c (tmux `molmo3`, window `eval`, logs/depth_eval.log) -> results/depth-eval-pointdit/. Done on spark-c and again on gpu-b (100/100 each): results/depth-eval-pointdit/{spark-c,gpu-b}/.
- [x] Write the result into `docs/LITERATURE.md` (keep it if it is bad for us). Go only if `pdit_s` or `pdit_ab` beats `moge_s`
      on AbsRel and delta1, indoor and outdoor. Done: LITERATURE.md section 8. Gate FAILED (tie indoors, worse outdoors, both machines).
App (only if the gate passes)
- [-] `app.js`: when `relative`, fit a*d + b (robust) to the samples, else keep the single `s`; label the surface from the answer's
      `model` (removes the hard-coded "MoGe-3 L" at app.js:260). Switch sidecars with `server.py --moge-url` (no server change). SKIPPED: gate failed.
- [-] smoke.sh, tests/e2e.py (dense step, splat cut %, 10 MP street + phone photo), rsync `static/` to spark-c. SKIPPED: no app change, so nothing new to test.
- [x] Docs (README, CLAUDE.md, docs/index.html, docs/DENSE_DEPTH.md); stop tmux jobs and tunnels. Done: README, docs/DENSE_DEPTH.md 11, LITERATURE.md 8; tmux jobs stopped on spark-c and gpu-b (no tunnels were open). Also CLAUDE.md (sidecar + --dense) and docs/index.html 7.7. The app did not change.
Not in scope: Apollo-Spatial-VLM (revisit after the gate; its torch 2.14.1 pin matches), DINOv3 inside Molmo3 (needs retraining).

## Fusion and multi-view branch

- [x] Create fusion-multiview from main.
- [x] Fix depth validity, scale parity, camera and point validation, and pin MoGe.
- [x] Isolate evaluation runs, fix scoring, save reusable predictions and compare fusion by scene.
- [x] Test camera estimates and speed up dense preview and rendering.
- [x] Find reusable landmark views and integrate multi-view geometry.
- [x] Verify and bundle CC0 examples for Notre-Dame and Florence with source credits.
- [x] Exercise the landmark, regression tests and document results and limits.

2026-12-13 local results (8B, MPS)

- API smoke passed, including 12×12 batched depth, nine rejected requests, seven images and video.
  A concurrent request displaced the old global counter during the first run. Added request IDs and verified the rerun.
- Browser E2E passed. Deterministic preview and evaluation replay tests passed. The MoGe replies in the preview test were fixtures.
- Notre-Dame (two CC0 photos) yielded 1,143 points, 0.33 px reprojection error and 6.37 m estimated camera separation
  from seven matches. Sceaux (seven photos) yielded 6,602 points, 0.33 px and 24.33 m from nine matches.
  The Sceaux 6×6 grid gave no valid depths, so Estimate scale targets triangulated features directly.
  No surveyed baseline is available for either example.
- Both spark-c and gpu-c failed DNS resolution. No remote deployment, live MoGe, new DIODE inference or 4B run.
  Keep the tested median default pending held-out evaluation of the new estimators and camera alternatives.

### Temporary CUDA validation (2026-12-13)

- [x] Verify the pinned MoGe checkpoint URL, match its hash to both caches and serve a 384×256 test map.
- [x] Pass API smoke and Chrome --dense --skip-phone on 8B and 4B. Kept the private phone photograph local.
- [x] Run 100 DIODE frames per model and reproduce all 200 rows offline. Count missing predictions in coverage.
- [x] Compare chunk limits 8, 16, 24 and 36 on six frames. Record tradeoffs in docs/LITERATURE.md section 10.
- [x] Retrieve results, close tunnels, release GPUs and remove both isolated workspaces. No deployment.
