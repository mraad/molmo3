# Molmo3 local server + Three.js app

- [x] Review model card: runs on Mac (MPS, bf16 ~17 GB of 128 GB), no CUDA-only code, sdpa attention
- [x] Download weights (35 GB fp32) to HF cache
- [x] `server.py`: FastAPI, one `/api/generate` endpoint (image, prompt, input points, known FoV) + serves `static/`
- [x] `static/`: vanilla JS + Three.js app: upload, presets for every image task, depth from point grid,
      camera marker + frustum + image plane + rays + 3D boxes + normals + masks, orbit / camera-POV view
- [x] `smoke.sh`: run 11 API cases on `test-images/sk_coffee.png` against the live server, save JSON
- [x] Verify in browser (screenshot)
- [x] `docs/index.html`: STE100 documentation

## 2026-12-07: blog reference, 2D/3D view, spark3 GPU

- [x] spark3: check SSH, GPU, arch, uv, disk, free memory
- [x] spark3: copy project (rsync), run `./server.py` in tmux with log file, CUDA bf16; fix only what breaks on CUDA/aarch64
- [x] Reach it from the Mac through an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 spark3`); server stays on 127.0.0.1
- [x] App: main-view toggle "2D image" / "3D scene"; 2D shows the photo with overlays (points, masks, paths, boxes) as in the blog figures
- [x] `tests/e2e.py`: cover the 2D view; run `smoke.sh` + e2e through the tunnel; new timings on the GPU
- [x] Docs: blog reference (sizes, capabilities, links, Ai2's benchmark claims marked as theirs), 2D/3D view, spark3 setup + GPU timings
- [x] Stop the spark3 tmux job and tunnel when done (or say what is left running)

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
- [x] spark3: pre-download 4B, run smoke + e2e on both models, record timings, stop tmux + tunnel
- [ ] not done: 4B / multi-view / video on MPS (M4 Max); videos longer than 8 frames

## 2026-12-07: Codex adversarial review fixes

- [x] server.py: count, byte and pixel limits checked from file sizes and headers before decoding (400/413); pixels decoded under the lock
- [x] app.js: an empty depth answer keeps the previous depth; "Detect depth" sends both requests to the model chosen at click time
- [x] smoke.sh: temp file + validate + atomic mv; new 6-image (400) and 36 MP header (413) cases
- [x] e2e.py: mocked empty depth answer keeps the samples
- [x] Verified on spark3: smoke (8B), e2e (8B, 4B) pass; server and tunnel stopped

## 2026-12-07: /simplify pass

- [x] app.js: one `in3d` rule, `addOrdered` for all ordered paths, `intInput` reads limits from index.html, `fail()` for user errors (not console errors), masks tinted at preview size and decoded in parallel, texture uploaded only while the 3D scene shows, no stored `surfaceMat`, box sign pattern written out
- [x] server.py: one media count, one decoded copy per request (two while a video is stacked), boolean mask without int64 temporary
- [x] e2e.py: ROOT path, `click_at`, no console-error workarounds; smoke + e2e (8B, 4B) pass on spark3

## 2026-12-07: depth progress bar

- [x] server.py: `Progress` streamer counts new tokens; `GET /api/progress` (no lock)
- [x] app: `<progress id="depthBar">` under the status; `showProgress` polls each 0.5 s, 12 tokens per depth point, matched by `max_new_tokens`
- [x] smoke.sh: progress equals the depth grid's `new_tokens`; e2e.py: bar fills to >= 0.5 and hides
- [x] Verified on spark3: smoke + e2e on 8B and 4B pass; docs, README, CLAUDE.md, user guide updated

## 2026-12-07: batch / multi-GPU benchmark, gc6 smoke test

- [x] tests/bench_depth.py: depth grid as 1 request, batched chunks, chunks over G GPUs (spark3, gc1)
- [x] smoke.sh: `OUT` override, so another node's results go to their own folder
- [x] gc6: server with `env -u LD_LIBRARY_PATH`, smoke 8B + 4B pass -> results/gc6/; server and tunnel stopped
- [x] docs/index.html 3, 4.5, 6.8, 7.1, 7.4, 8, 9, 10.1; README; CLAUDE.md

## 2026-12-07: batched depth chunks, grid up to 16x16

- [x] server.py: `chunk` form field splits points into equal chunks (max 16), one batched generate, merged answer with `chunks`
- [x] app: depth grid sent with `chunk=36`, reads all `points_3d` elements; progress per chunk; grid max 32 (MAX_CHUNKS 32)
- [x] smoke.sh: 12x12 chunked case (>= 108/144), `chunk=-1` 400; smoke 8B+4B and e2e 8B+4B pass on gc6; earlier answers unchanged
- [x] Street photo: 12x12 108/144 in 12.0 s, 16x16 160/256 in 11.5 s (gc6); docs, README, CLAUDE.md, user guide

## 2026-12-08: dense depth scaled by Molmo3 (docs/LITERATURE.md items 1 and 2), branch `dense-depth`

- [x] docs/LITERATURE.md: literature review + next steps; README links it
- [x] `moge_server.py`: separate uv script (Apollo's proven pins: torch 2.14.1, MoGe commit 74fbce0), MoGe-3 L fp16,
      `POST /depth` -> float16 metric depth + mask at ~384 px on the longer side, + FoV; own port (8001). server.py pins untouched
- [x] `server.py`: forward `POST /api/dense_depth` to the sidecar (400/503 when it is not running)
- [x] `tests/depth_eval.py`: seeded DIODE val subset (~100 frames, half indoor / half outdoor, copied from spark1);
      per frame: Molmo3 6x6 (+ FoV) via /api/generate, MoGe via /api/dense_depth; score on DIODE-valid ∩ MoGe-valid pixels:
      Molmo3 + IDW (exact port of app.js, checked against one browser value), MoGe alone, MoGe x s (s = median Molmo3/MoGe
      at valid grid points), oracle GT-median rescale; AbsRel + δ1, indoor/outdoor; Molmo3 coverage (-1 depths) separately
- [x] Run on gc6 (both models, tmux + logs), save results/depth-eval/, write the result into docs/LITERATURE.md (keep it if it is bad for us)
- [x] App, only if MoGe x s beats IDW: after "Detect depth" fetch the dense map; `interpolateDepth` samples it bilinearly x s,
      `hasDepthCell` uses the MoGe mask; IDW stays the fallback; s recomputed when depth samples change
- [x] e2e: dense depth step; recheck the 16x16 splat overview + cut %; maximum input: 10 MP street photo and phone photo
- [x] Docs (README, CLAUDE.md, docs/index.html), stop gc6 tmux jobs and tunnels
