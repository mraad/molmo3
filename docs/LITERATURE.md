# Literature review: from Molmo3 depth points to dense depth and splats

Review date: 2026-12-08. Scope: work that could improve the path "Molmo3 depth at N×N points → IDW → mesh or splats".

## Summary

- Dense single-image depth models give sharp shape but often the wrong absolute scale.
- Molmo3 gives metric depth, but only at the grid points. IDW between them has no edges, so the mesh and splats form a "rubber sheet" at object edges.
- The two are complementary: use a dense model for the shape and Molmo3's points for the scale.
- Scale is the bottleneck on both sides. Molmo3's relative depth is good, but its scale drifts on new sources (section 4). A sharper dense model does not fix that.
- Molmo3 can also take a metric depth map as input (section 4). The pinned Hugging Face code does not expose it, and it is not tested here.

Papers marked *(title only)* were seen only as a title or in a reference list. Their content is not checked.

## 1. Dense depth from one image (could replace IDW)

| Work | Finding |
| --- | --- |
| Jetson AGX Orin depth benchmark ([arXiv 2610.27199](https://arxiv.org/abs/2610.27199v1)) | Depth Anything 3 Metric-L: best monocular speed/accuracy (about 12% AbsRel in 33 ms with the true focal length). MoGe-2: best shape after an oracle rescale (3.8% vs 6.0% for Depth Anything 3). Monocular models have 17–46% flying pixels, against 2–9% for learned stereo. |
| "What the Averages Hide" ([arXiv 2611.20518](https://arxiv.org/abs/2611.20518)) | Metric depth models fail in everyday scenes mostly on scale. Apollo-Spatial-VLM `eval/README.md` applies its definitions to DIODE. |
| Apollo-Spatial-VLM `eval/README.md` (our own, DIODE val, 771 frames) | MoGe-3 ViT-L: δ1 0.53, scale 0.91. DA3METRIC-LARGE: δ1 0.12, scale 0.72. MoGe-3 also has the better shape (aligned AbsRel 0.216 vs 0.303). |
| Depth Anything 3, ICLR 2026 ([arXiv 2511.10647](https://arxiv.org/abs/2511.10647v1), [code](https://github.com/ByteDance-Seed/Depth-Anything-3)) | One model for any number of views: depth, camera poses and Gaussian splats. Metric depth comes from a separate checkpoint (DA3METRIC-LARGE). In the Orin benchmark its error grows with input size (12.3% AbsRel at 350×504, 54.9% at full resolution). Licenses: Large and Giant CC BY-NC 4.0, Base Apache 2.0. |

For one image, the numbers above do not support a change from MoGe-3 to Depth Anything 3. Depth Anything 3 adds something for
several views or a video (poses and consistent depth), which the app shows in 2D only.

A search summary says that a reproduction paper could not match MoGe-3's published metric depth numbers and that the authors
confirmed the difference. The paper was not opened. Our DIODE numbers (section 6) are our own measurements.

## 2. Dense depth from a few metric points (depth completion)

These take sparse metric points as input, which is what Molmo3 gives.

| Work | Idea |
| --- | --- |
| Prior Depth Anything, ICLR 2026 ([arXiv 2505.10565](https://arxiv.org/abs/2505.10565v1), [project](https://prior-depth-anything.github.io)) | Any incomplete metric prior (sparse points, low resolution, holes). Tested down to 100 points. Our 32×32 grid gives 1,024. |
| Any2Full, ECCV 2026 ([arXiv 2603.05711](https://arxiv.org/pdf/2603.05711), [code](https://github.com/zhiyuandaily/Any2Full)) | Sparse depth as a scale prompt to a monocular model, in one stage, for any density. Code and checkpoints are public; Apache-2.0 according to a third-party model card. |
| Prompt Depth Anything ([arXiv 2412.14015](https://www.alphaxiv.org/abs/2412.14015)) | The original idea: prompt Depth Anything with low-cost LiDAR. |
| Large Depth Completion Model ([arXiv 2605.30115](https://arxiv.org/pdf/2605.30115)) | A Poisson-based coarse map before the model refines it. |

## 3. Splats from one image

| Work | Note |
| --- | --- |
| SHARP, ICLR 2026 ([arXiv 2512.10685](https://arxiv.org/html/2512.10685v2), [code](https://github.com/apple/ml-sharp)) | Still the reference. Metric splats in under 1 s. See `ml-sharp/docs/lessons-learned-2026-12.md`. |
| UniSHARP, PhGS, AnyPrune | Wider cameras, fewer splats. No code yet (from the ml-sharp review). |
| TokenGS, F4Splat, ViewSplat ([2610.23039](https://arxiv.org/abs/2610.23039), [2603.21304](https://arxiv.org/html/2603.21304), [2603.25265](https://arxiv.org/html/2603.25265)) | Need several views. |

No 2026 single-image method that clearly beats SHARP was found.

## 4. Vision-language models and metric 3D

[Molmo3 technical report](https://allenai.org/papers/molmo3) (read in full for depth; all numbers are Ai2's own):

- **Depth-Eval** (δ1.25 at 10 given points per image, 17 datasets): Molmo3-4B 83.6, Molmo3-8B 83.0, MoGe-2 63.9, MoGe-3 63.1,
  Gemini 4 Argon 62.0.
- **Indoor and outdoor scenes: MoGe is ahead.** MoGe-2 90.7, MoGe-3 88.5, Molmo3-4B 85.6, Molmo3-8B 83.6. Molmo3's lead comes
  from driving (87.9 against 72.4), egocentric and robot scenes.
- **Scale drifts on new sources.** On ETH3D (not in training) Molmo3-4B has 59.5, and 91.6 after one rescale per image. The
  relative depth is good; the scale is not. This agrees with our DIODE outdoor result (section 6).
- The report does not compare with Depth Anything. DIODE is not in Depth-Eval.
- **Depth as input** (report B.4, Table 58): Molmo3 accepts a metric depth map with the image (255 log-spaced bins, 0.1 m to
  250 m, one code for "no depth"). With ground-truth depth, a stage-1 4B model went from 82.7 to 99.4 on indoor and outdoor
  scenes. The gain is small where the map is sparse (driving LiDAR: +3.5). The pinned Hugging Face code has no depth-map input.
- Sky and non-photographic images get no depth (validity flag 0). This explains the points without a depth in section 6.
- Ai2's [demo page](https://narrative.allen.ai/molmo3) builds the room with MoGe-3 and draws Molmo3's answers on it. This is
  the design the app uses.

Other vision-language models that give depth:

- DepthVLM, "Unlocking Dense Metric Depth Estimation in VLMs" ([arXiv 2605.15876](https://arxiv.org/abs/2605.15876),
  [project](https://depthvlm.github.io/)) *(abstract only)*: a depth head on a VLM gives a full depth map in one pass. The
  authors claim it beats Depth Anything 3. A 4B checkpoint is public.
- DepthLM, ICLR 2026 ([arXiv 2509.25413](https://arxiv.org/abs/2509.25413v2)) *(abstract only)*: depth at a point as text, no
  depth head. It has 75.5 on the indoor and outdoor part of Molmo3's Depth-Eval.
- "Seeing Is Not Measuring" ([arXiv 2609.29073](https://arxiv.org/pdf/2609.29073)) *(title only)* and [M3SunAgent](https://arxiv.org/pdf/2610.07982) *(title only)*: a VLM calls a depth tool instead of estimating depth itself.
- "Where Do VLMs Fail at 3D Reasoning?" ([arXiv 2610.39639](https://arxiv.org/pdf/2610.39639)) *(title only)*.
- DepthEvidence ([arXiv 2609.31103](https://arxiv.org/pdf/2609.31103)) *(title only)*.

## 5. Next steps, in order

1. **Measure.** On a seeded DIODE val subset (dense laser ground truth), score Molmo3 6×6 + IDW, MoGe-3 L alone, MoGe-3 L scaled to Molmo3's points, and an oracle rescale. Done: section 6.
2. **Scale a dense model to Molmo3's points in the app.** One scale factor s = median(Molmo3 depth / MoGe depth) at the grid points, then the mesh and splats sample the scaled dense map instead of IDW. Done: the app does this when `moge_server.py` runs.
3. **Depth completion** (Prior Depth Anything or Any2Full) if one scale factor is not enough.
4. **Molmo3 results inside SHARP splats**, through SHARP's `.ply`; also a cross-check of the two models' scales.
5. **Tune the splat depth-break cut** (`SPLAT_MAX_STRETCH`, now 5; try 8–10).
6. **Depth as input.** Give Molmo3 the MoGe-3 map and score it on the DIODE subset. Blocked (checked 2026-12-08): the
   released checkpoints have no weights for the depth layer (no such name in `model.safetensors.index.json`, and
   `modeling_molmo3.py` has no depth path, also at the newest commit `b00d957`), and Ai2's
   [GitHub repository](https://github.com/allenai/molmo3) says "Code coming soon". The risk when it comes: Molmo3 may only
   repeat MoGe's scale error.
7. **Depth Anything 3 for several views or a video**, only if 3D is wanted there.

## 6. Result of step 1: DIODE eval (2026-12-08)

`tests/depth_eval.py` on gc6: 100 DIODE val frames (seeded, 50 indoor and 50 outdoor), Molmo3-8B 6×6 grid (with the FoV
request, as in the app), MoGe-3 L through `moge_server.py`. Scored on the pixels every method covers. δ1 = share of pixels
within ×1.25 of the truth (higher is better). Fail = δ1 < 0.5. Raw rows: `results/depth-eval/`.

| Method | All δ1 | All AbsRel | All fail | Indoor δ1 | Indoor AbsRel | Outdoor δ1 | Outdoor AbsRel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Molmo3 points + IDW (the app before) | 0.609 | 0.501 | 32% | 0.714 | 0.218 | 0.504 | 0.785 |
| MoGe-3 L alone | 0.527 | **0.296** | 48% | 0.485 | 0.221 | 0.570 | **0.371** |
| **MoGe-3 L × s** (s from the Molmo3 points) | **0.676** | 0.414 | **30%** | **0.776** | **0.186** | **0.576** | 0.642 |
| Oracle: MoGe-3 L × the ground-truth scale | 0.841 | 0.186 | 11% | 0.941 | 0.069 | 0.741 | 0.303 |

- MoGe × s beats IDW on every overall score, and on 75 of 100 frames (δ1). The app now uses it (step 2).
- Indoors, Molmo3's scale is better than MoGe's: median point error 11.5% against 20.8%. MoGe alone reads indoor
  depth at about 0.6–0.8 of the truth, so 52% of indoor frames fail on scale alone.
- Outdoors it is mixed. δ1 is the same as MoGe alone, but AbsRel is worse (0.642 against 0.371). Molmo3 overestimates some
  far scenes by 2–3× (scene 00022), and the one scale carries that error to the whole map.
- The oracle row shows that a better scale is worth more than anything else here: MoGe's shape is good (δ1 0.84 at the right scale).
- Molmo3 gave a depth for 98.5% of the grid points (97% outdoors). It took about 11 s per frame on one RTX PRO 6000;
  MoGe took 0.1 s.

## 7. Result: the MoGe map as a second image (2026-12-08)

A workaround test for step 6, because the real depth-input layer is not released. `tests/depth_input_eval.py` on gc6: the
same 100 DIODE frames, Molmo3-8B, the same 6×6 points asked three times: the image alone, and the image plus the MoGe-3 map
drawn as a grey or a colour (turbo) picture, with the near and far distance given in the prompt. Molmo3 was not trained
for this. Scored at the points (not the pixels, so the numbers differ from section 6): mean δ1 per frame and the mean
of the per-frame median AbsRel. 97 frames have a score. Raw rows: `results/depth-input-eval/`.

| Method | All δ1 | All AbsRel | Indoor δ1 | Indoor AbsRel | Outdoor δ1 | Outdoor AbsRel |
| --- | --- | --- | --- | --- | --- | --- |
| Molmo3, image alone | 0.668 | 0.270 | 0.762 | 0.160 | 0.568 | 0.387 |
| Molmo3 + grey depth picture | 0.679 | 0.256 | 0.808 | 0.133 | 0.541 | 0.386 |
| Molmo3 + colour depth picture | 0.689 | 0.242 | 0.808 | 0.132 | 0.562 | 0.358 |
| MoGe-3 L alone | 0.525 | **0.203** | 0.484 | 0.213 | 0.569 | **0.192** |
| MoGe-3 L × s (the app today) | 0.685 | 0.250 | 0.772 | 0.165 | **0.592** | 0.341 |

- Overall the gain is not clear: +0.021 δ1 for the colour picture, 95% interval −0.015 to +0.056 (bootstrap over frames).
  37 frames are better, 19 worse, 41 the same.
- Indoors there is a small gain: +0.046 δ1 (interval +0.007 to +0.089). Outdoors there is none (−0.007).
- On 2 of 50 outdoor frames (00022, 00024), neither picture condition returned a depth for an image-1 point, while the
  image alone answered all 36. The cause was not checked. The table covers the 97 frames where every condition answered
  (a third outdoor frame, 00023 290, had too few answers in every condition). Counted as failures, these two frames would
  lower the picture rows further. Over all 100 frames the picture conditions answered fewer points: 96.5% (grey) and
  96.7% (colour) against 98.5% for the image alone.
- Molmo3 does not read the picture much. The median distance between its answers and the MoGe map changes from 37% to 32%.
- The result equals MoGe × s (0.689 against 0.685), which needs no second Molmo3 request with a second image.
- Decision: not added to the app. The real depth-input layer stays the open step.

## Limits

- Section 7 used one prompt wording and two colour codes. Other wordings were not tried.

- Several papers were seen by title only (marked above).
- The license and code release of Prior Depth Anything were not checked. Those of Any2Full and Depth Anything 3 come from
  search summaries, not from the license files.
- The depth-as-input gain was measured with ground-truth depth. No one has measured it with an estimated map.
- Ai2's Depth-Eval uses held-out splits of datasets that are also in Molmo3's training data, except ScanNet++, iBims-1 and ETH3D.
- The MoGe-2 and MoGe-3 numbers come from different benchmarks and are not comparable.
