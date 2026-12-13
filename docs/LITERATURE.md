# Literature review: from Molmo3 depth points to dense depth and splats

Review date: 2026-12-08. Scope: work that could improve the path "Molmo3 depth at N×N points → IDW → mesh or splats".

## Summary

- Dense single-image depth models give sharp shape but often the wrong absolute scale.
- Molmo3 gives metric depth, but only at the grid points. IDW between them has no edges, so the mesh and splats form a "rubber sheet" at object edges.
- The two are complementary: use a dense model for the shape and Molmo3's points for the scale.
- Scale is the bottleneck on both sides. Molmo3's relative depth is good, but its scale drifts on new sources (section 4). A sharper dense model does not fix that.
- Molmo3 can also take a metric depth map as input (section 4). The pinned Hugging Face code does not expose it, and it is not tested here.
- A newer dense model does not help either (section 8, 2026-12-10). PointDiT (ICML 2026, DINOv3 encoder) fitted to the
  same Molmo3 points ties MoGe-3 L × s indoors and is worse outdoors, on two machines. With the right scale both models
  are good (δ1 0.83–0.84); fitted to Molmo3's 36 points both drop to δ1 0.66–0.68. The points, not the model, set the ceiling.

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
8. **A DINOv3-based dense model instead of MoGe-3 (DINOv2).** PointDiT-L and PointDiT-H as a sidecar, scored with the
   same Molmo3 points. Done: section 8. Not adopted.

## 6. Result of step 1: DIODE eval (2026-12-08)

`tests/depth_eval.py` on gpu-c: 100 DIODE val frames (seeded, 50 indoor and 50 outdoor), Molmo3-8B 6×6 grid (with the FoV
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

A workaround test for step 6, because the real depth-input layer is not released. `tests/depth_input_eval.py` on gpu-c: the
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

## 8. Result: PointDiT (DINOv3) as the dense model (2026-12-10)

**Question.** Both dense models tried so far (MoGe-3 here, DA3 in Apollo-Spatial-VLM) use a DINOv2 encoder. Molmo3's own
encoder is SigLIP2, so DINOv3 can enter only through the dense-depth sidecar. Does a DINOv3-based dense model, fitted to the
same Molmo3 points, give a better surface than MoGe-3 L × s?

**Model.** [PointDiT](https://github.com/google-research/pointdit) (Xu et al., ICML 2026,
[arXiv 2607.02515](https://arxiv.org/abs/2607.02515); Apache-2.0 code, weights on Hugging Face `haofeixu/pointdit`): a plain ViT that denoises a per-pixel 3D point map, conditioned on a frozen DINOv3 encoder. Two sizes
were tried, both the 512×512 "mixdata" checkpoints with 3 Euler steps:

| | PointDiT-L | PointDiT-H |
| --- | --- | --- |
| Diffusion transformer | 463M parameters | 959M |
| DINOv3 encoder (frozen) | ViT-L/16, 308M | ViT-H+/16, 847M |
| Paper benchmark (7 datasets, ×100) | Rel_p 4.85, Rel_d 3.09 | Rel_p 4.39, Rel_d 2.75 |

The DINOv3 weights are gated (DINOv3 License: no redistribution; ITAR, military and warfare uses are prohibited). They stay on
the GPU nodes in the PointDiT checkout, never in this repository.

**Output is relative.** PointDiT predicts a point map centred on its mean point and divided by the mean distance (OpenCV
frame: x right, y down, z forward; only its .ply export flips y and z). So true depth = a·z + b with unknown a > 0 **and** b.
`pointdit_server.py` sends z shifted to stay > 0 (0 still means "no depth"), sky as 0, and `"relative": true`. One scale
factor is not enough for such a map; the evaluation therefore adds a robust affine fit.

**Method.** `tests/depth_eval.py --dense moge=…,pditL=…,pditH=…` on the same 100 DIODE val frames as section 6 (50 indoor,
50 outdoor), Molmo3-8B 6×6 grid with the FoV request. The three sidecars are queried directly with the same image bytes, so
all maps share one set of Molmo3 points per frame. Scored on the pixels every method covers (DIODE valid ∩ every map valid
∩ grid cells with a Molmo3 depth; mean 687k pixels per frame). Rows, for each map:

- `_s`: one scale s = median(Molmo3 depth / map) at the Molmo3 points (what the app does).
- `_ab`: a·map + b, an L1 fit (iteratively reweighted least squares) to the Molmo3 points; a single scale if the fit is
  not increasing.
- `_oracle_s`, `_oracle_ab`: the best single scale (median ratio) and the least-squares affine fit to the ground truth.

The whole run was done twice, on two different machines (see "Two machines" below). Raw rows, summaries and logs:
`results/depth-eval-pointdit/gpu-b/` and `results/depth-eval-pointdit/spark-c/`.

### 8.1 Results (gpu-b, all 100 frames)

| Surface | All δ1 | All AbsRel | All fail | Indoor δ1 | Indoor AbsRel | Outdoor δ1 | Outdoor AbsRel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Molmo3 points + IDW | 0.609 | 0.501 | 32% | 0.714 | 0.217 | 0.504 | 0.785 |
| MoGe-3 L alone (metric) | 0.529 | **0.294** | 48% | 0.487 | 0.220 | 0.571 | **0.369** |
| **MoGe-3 L × s (the app today)** | **0.677** | 0.413 | **29%** | 0.777 | 0.186 | **0.577** | 0.639 |
| MoGe-3 L, affine fit | 0.665 | 0.415 | 30% | 0.776 | 0.181 | 0.554 | 0.650 |
| PointDiT-L × s | 0.500 | 0.503 | 54% | 0.547 | 0.298 | 0.453 | 0.707 |
| PointDiT-L, affine fit | 0.665 | 0.430 | 31% | **0.778** | 0.182 | 0.552 | 0.679 |
| PointDiT-H × s | 0.489 | 0.504 | 54% | 0.531 | 0.304 | 0.446 | 0.704 |
| PointDiT-H, affine fit | 0.673 | 0.429 | 30% | **0.778** | **0.181** | 0.567 | 0.676 |
| Oracle: MoGe-3 L, best scale | 0.844 | 0.184 | 11% | 0.945 | 0.067 | 0.743 | 0.300 |
| Oracle: MoGe-3 L, best affine | 0.835 | 0.182 | 12% | 0.941 | 0.053 | 0.729 | 0.312 |
| Oracle: PointDiT-L, best affine | 0.832 | 0.212 | 15% | 0.950 | 0.056 | 0.714 | 0.368 |
| Oracle: PointDiT-H, best affine | 0.835 | 0.206 | 12% | 0.946 | 0.053 | 0.724 | 0.359 |

The same run on spark-c (all 100 frames), main rows:

| Surface | All δ1 | All AbsRel | All fail | Indoor δ1 | Indoor AbsRel | Outdoor δ1 | Outdoor AbsRel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Molmo3 points + IDW | 0.609 | 0.502 | 32% | 0.714 | 0.218 | 0.503 | 0.787 |
| **MoGe-3 L × s** | **0.677** | **0.412** | **29%** | **0.778** | 0.186 | **0.576** | **0.639** |
| MoGe-3 L, affine fit | 0.664 | 0.417 | 31% | 0.777 | 0.181 | 0.552 | 0.652 |
| PointDiT-L, affine fit | 0.668 | 0.420 | 31% | **0.778** | **0.181** | 0.557 | 0.659 |
| PointDiT-H, affine fit | 0.669 | 0.430 | 29% | 0.772 | 0.182 | 0.567 | 0.677 |

Paired differences per frame (95% bootstrap interval over frames, 2000 resamples; positive δ1 = first surface better):

| Comparison | Machine | All δ1 | Better / worse / same | All AbsRel | Outdoor AbsRel |
| --- | --- | --- | --- | --- | --- |
| PointDiT-L affine − MoGe × s | gpu-b | −0.011 (−0.035 … +0.010) | 37 / 60 / 3 | +0.018 (−0.004 … +0.038) | +0.040 (+0.004 … +0.076) |
| PointDiT-L affine − MoGe × s | spark-c | −0.009 (−0.033 … +0.014) | 40 / 57 / 3 | +0.007 (−0.018 … +0.031) | +0.020 (−0.031 … +0.064) |
| PointDiT-H affine − MoGe × s | gpu-b | −0.004 (−0.023 … +0.017) | 38 / 59 / 3 | +0.016 (−0.005 … +0.038) | +0.037 (−0.002 … +0.077) |
| PointDiT-H affine − MoGe × s | spark-c | −0.007 (−0.025 … +0.012) | 38 / 59 / 3 | +0.017 (−0.004 … +0.040) | +0.039 (−0.000 … +0.079) |
| PointDiT-L affine − MoGe affine | gpu-b | +0.000 (−0.018 … +0.020) | 49 / 47 / 4 | +0.015 (−0.004 … +0.042) | +0.030 (−0.010 … +0.082) |
| PointDiT-H affine − PointDiT-L affine | gpu-b | +0.007 (−0.007 … +0.024) | 54 / 42 / 4 | −0.002 (−0.010 … +0.005) | −0.003 (−0.019 … +0.012) |
| MoGe affine − MoGe × s | gpu-b | −0.012 (−0.029 … +0.006) | 36 / 59 / 5 | +0.003 (−0.025 … +0.027) | +0.010 (−0.042 … +0.056) |
| PointDiT-L affine − PointDiT-L × s | gpu-b | **+0.165 (+0.119 … +0.210)** | 74 / 25 / 1 | **−0.072 (−0.113 … −0.027)** | −0.027 (−0.101 … +0.046) |
| MoGe × s − IDW | gpu-b | **+0.067 (+0.044 … +0.090)** | 76 / 21 / 3 | **−0.088 (−0.130 … −0.054)** | −0.145 (−0.220 … −0.083) |

### 8.2 Findings

- **The gate fails.** The plan required PointDiT to beat MoGe × s on AbsRel and δ1, indoors and outdoors. On both machines
  it ties indoors (every fitted surface lands at AbsRel 0.181–0.186, δ1 0.772–0.778) and is worse outdoors (AbsRel
  0.66–0.68 against 0.64; on gpu-b the 95% interval of the PointDiT-L outdoor gap, +0.040, excludes 0). PointDiT-L beats MoGe × s
  on only 37–40 of 100 frames.
- **PointDiT-H is not better than PointDiT-L here** (54 / 42 frames, all intervals cross 0), although its paper benchmark
  is better. On DIODE with Molmo3's scale the difference does not show.
- **One scale does not work for PointDiT** (δ1 0.49–0.50, 54% fail): its map has an unknown offset. The affine fit is
  required (+0.165 δ1). Even the best single scale from the ground truth gives only δ1 0.61 (`pditL_oracle_s`).
- **The affine fit does not help MoGe** (−0.012 δ1, 36 / 59 frames). MoGe's map is metric with a good offset; the extra
  parameter fits the noise of 36 Molmo3 points. So the app keeps one scale for MoGe.
- **The ceiling is Molmo3's points, not the dense model.** Fitted to the ground truth, all four surfaces reach δ1
  0.83–0.84 (PointDiT is equal indoors, AbsRel 0.053–0.056, and a little worse outdoors, 0.36 against 0.30–0.31).
  Fitted to the Molmo3 points, all drop to δ1 0.66–0.68. Molmo3's median point error is 14.6% (MoGe's metric points:
  19.6%), and outdoors it is wrong by 2–3× on some far scenes (section 6), which no dense model can repair.
- **MoGe × s reproduces section 6**: δ1 0.676 on gpu-c (2026-12-08), 0.677 on gpu-b and on spark-c (same frames). IDW 0.609 on
  all three. Molmo3 answered 98.5% of the grid points (97.1% outdoors), as before.
- **Speed: PointDiT-L is faster per warm request, by the most on the GB10** (0.17 s against 0.41–0.43 s). On gpu-b the
  gain is small, PointDiT-H only ties MoGe, and inside the evaluation (with the PNG upload) PointDiT was a little slower
  there. Warm `POST /depth`, median of 5 after one warm-up, measured with curl on the node:

  | Sidecar | spark-c, 3 MP photo | spark-c, DIODE 1024×768 | gpu-b, 3 MP photo | gpu-b, DIODE 1024×768 |
  | --- | --- | --- | --- | --- |
  | MoGe-3 L (fp16) | 0.43 s | 0.41 s | 0.14 s | 0.12 s |
  | PointDiT-L (bf16) | **0.17 s** | **0.17 s** | **0.10 s** | **0.10 s** |
  | PointDiT-H (bf16) | 0.36 s | 0.36 s | 0.12 s | 0.13 s |

  PointDiT resizes every image to the ~32×32-token budget it was trained on, so its time hardly depends on the input size.
  Inside the evaluation (PNG upload included) the mean per request was: spark-c MoGe 0.40 s, PointDiT-L 0.17 s, PointDiT-H
  0.37 s; gpu-b 0.21, 0.25, 0.26 s. First call after start on gpu-b: MoGe 24 s (Triton compiles its kernels), PointDiT-L
  and PointDiT-H about 2 s.
- **Decision: not added to the app.** `pointdit_server.py` and the `--dense` evaluation stay as tools. The app keeps
  MoGe-3 L × s. A better scale source (more or better Molmo3 points, or depth completion, step 3) is worth more than a
  better dense model.

### 8.3 Two machines

The run was done on spark-c (DGX Spark: one GB10, aarch64, 121 GB unified memory) and on gpu-b (AWS:
2× RTX PRO 6000 Blackwell Server Edition, x86_64, 499 GB RAM; Molmo3 on GPU 0, the three sidecars on GPU 1). Same code,
same frames, same weights (sha256 prefixes checked on both), torch 2.14.1+cu130 on both. One difference: the spark-c
`pditL`/`pditH` servers were started before the `cudnn.benchmark` line was added (8.4), gpu-b's after. On the GB10 that line
changes nothing: there the sidecar matches PointDiT's demo exactly both without and with it (L and H).

| | spark-c | gpu-b |
| --- | --- | --- |
| Molmo3-8B, FoV + 6×6 depth per frame | 39.7 s | **10.5 s** |
| Whole evaluation (100 frames × per-frame time, 3 sidecars) | about 70 min | about 19 min |
| GPU memory while serving (Molmo3 / MoGe / PointDiT-L / PointDiT-H) | 16.8 / 1.6 / 3.2 / 7.4 GB | 17.2 / 2.0 / 3.5 / 7.7 GB |

- **Same answers, within noise.** Molmo3 returned the same number of points on all 100 frames. The fitted MoGe scale s
  differs by a median of 0.15% (max 2.6%; 13 frames over 1%, none over 5%). The Molmo3 FoV differs on 71 frames, by a
  median of 0.04° (max 2.25°): bf16 arithmetic differs between the GPUs, and generation amplifies it slightly.
- **Per-frame scores agree.** Mean |Δδ1| between machines: IDW 0.005, MoGe × s 0.004, PointDiT affine 0.010; oracle rows
  ≤ 0.0015. A few frames move more where Molmo3's points moved (largest: PointDiT-H affine on
  `00020_00185_indoors_350_030`, δ1 0.819 against 0.547). The averages over 100 frames agree to ±0.004 δ1.
- **The dense maps themselves agree.** The same 6 images sent to both machines' sidecars: valid masks agree on ≥ 99.98%
  of pixels; after the best affine alignment the median relative depth difference is 0.001–0.07% (99th percentile
  0.1–1.7%).
- **The conclusion is the same on both machines.** The machine changes speed, not the result.

### 8.4 Engineering notes (from building the sidecar)

- **Exact match with PointDiT.** `./pointdit_server.py --variant L|H --check PLY IMAGE` runs PointDiT's 512×512 demo image
  through the sidecar and compares with the demo's own .ply. It matches exactly (max |dz| = 0) for L (216,687 points on
  spark-c, 216,792 on gpu-b) and H (216,438 / 216,464). The point counts differ between the GPU types because bf16 moves a few
  pixels across the sky and edge masks, so a reference .ply must come from the same GPU model.
- **`cudnn.benchmark` matters.** PointDiT's `main.py` sets `torch.backends.cudnn.benchmark = True`. Without it the sidecar
  still matched on the GB10 but differed by about 51 (L) and 54 (H) mask pixels on the RTX PRO 6000; with it, the check is
  exact on both GPU types, for L and H (checked after the change on gpu-b and spark-c).
- **EXIF.** PointDiT's wild-image loader ignored the EXIF orientation, so phone photos (e.g. `test-images/toast_bread_jam_wine.jpeg`,
  orientation 6) were predicted sideways. Fixed in branch `fix/wild-images-exif` (commit `cb65cb9`) of the fork https://github.com/mraad/pointdit;
  the sidecar also applies `ImageOps.exif_transpose` itself.
- **Sky.** PointDiT's sky rule is on by default (norm of the raw output > 2.9). On the street photo it missed most of the sky
  (~660k pixels left at mid-depth), so sky is not reliably 0 outdoors.
- **Flying points.** PointDiT's .ply export also drops depth-edge "flying points", but it tests them on the zero-centred z, so
  only pixels whose local maximum is > 0 can be flagged. The sidecar does not use that mask (MoGe's mask has none either).
- **Memory.** One-shot PointDiT runs (model load included) peaked at 24 GB (L) and 55 GB (H) of host memory on a Spark;
  the long-running sidecars use 3.2 / 7.4 GB of GPU memory.

## Limits

- Section 7 used one prompt wording and two colour codes. Other wordings were not tried.

- Several papers were seen by title only (marked above).
- The license and code release of Prior Depth Anything were not checked. Those of Any2Full and Depth Anything 3 come from
  search summaries, not from the license files.
- The depth-as-input gain was measured with ground-truth depth. No one has measured it with an estimated map.
- Ai2's Depth-Eval uses held-out splits of datasets that are also in Molmo3's training data, except ScanNet++, iBims-1 and ETH3D.
- The MoGe-2 and MoGe-3 numbers come from different benchmarks and are not comparable.
- Section 8 used one dataset (DIODE val, 100 frames) and one grid (6×6). With more Molmo3 points the affine fit may
  gain on the single scale; that was not tested. PointDiT's own 7-dataset benchmark was not rerun here.
- Section 8 did not use PointDiT's depth-edge mask, and its sky rule misses some sky (8.4). Both could cost PointDiT a
  little outdoors; neither changes the indoor tie or the ceiling set by the Molmo3 points.
- One frame can score very differently on two machines (up to 0.38 δ1 for PointDiT-L affine) when bf16 changes a few
  Molmo3 answers (section 8.3). Compare averages over frames, not single frames.

## 9. Fusion review and offline replay (2026-12-13)

The GPU-B rows in section 8 contain scores for both raw MoGe and scaled MoGe on the same pixels.
For each frame I selected the raw score when the fitted scale fell outside [0.5, 2], and the scaled
score otherwise. This tests a decision rule using saved predictions. It requires no new inference.
Scene-balanced means give each of the six scene IDs the same weight.

| Rule | Frame δ1 ↑ | Frame AbsRel ↓ | Scene δ1 ↑ | Scene AbsRel ↓ |
| --- | ---: | ---: | ---: | ---: |
| Raw MoGe | 0.5292 | 0.2944 | 0.5455 | 0.2963 |
| Median scale | 0.6767 | 0.4128 | 0.7115 | 0.3733 |
| Fall back outside [0.5, 2] | 0.6968 | 0.3365 | 0.7133 | 0.3357 |

The rule changes nine frames. All six affected outdoor frames are in scene 00022. Excluding that scene,
δ1 drops from 0.7870 to 0.7737 under the rule. The [DIODE acquisition notes](https://diode-dataset.org/)
explain why crops from one scan are correlated. These 100 images represent 20 scans. Keep the median in
the app until a rule works on held-out scenes. The two machines repeat the same scenes.

[What the Averages Hide](https://arxiv.org/abs/2611.20518) motivates checking individual scale failures.
The median rescues 29 raw MoGe failures while introducing 10 new failures. The scale-aligned rows in
sections 6 and 8 use median(gt) / median(map), a reference that need not maximize δ1. The old section 7
comparison also restricted the fit to common scoring points. The updated evaluator fits all valid RGB
and MoGe pairs before scoring. The historical table has not been recomputed.

[FounRef](https://arxiv.org/abs/2609.29224) checks sparse measurements against a frozen prior.
Its LiDAR measurements differ from Molmo3 predictions, which can agree on a wrong scale.
The new evaluator tests three hypotheses for metric maps. The guard above is one. A second rejects log
ratios beyond three scaled median absolute deviations (minimum tolerance 0.05) and uses the median
remaining log ratio. A third shrinks that correction toward zero when support is low, dispersion is
large, or the correction itself is extreme. The constants are experimental. These two new methods need
the raw correspondences absent from the historical rows. [LIFT](https://arxiv.org/abs/2611.10729)
suggests testing spatial corrections if residuals on held-out scenes show regional bias.

Against the evaluator's assumed 60° reference, the GPU-B median horizontal FoV error is 5.92° for
MoGe and 10.90° for Molmo3. Check real intrinsics and 3D placement before switching camera defaults.
A shared point cloud now provides another way to check scene consistency. Its reprojection error measures
image alignment and cannot establish metric accuracy.

## 10. Testing the scale correction on both models (2026-12-13)

We reran the same 100 DIODE images on eight RTX PRO 6000 GPUs. Four workers per model
processed disjoint quarters of the images, with the same split for both models. Each request used
a 6×6 grid, one chunk of 36 points and a separate FoV request. The workers shared one MoGe-3 L
sidecar. We used the [checkpoint containing model.pt](https://huggingface.co/Ruicheng/moge-3-vitl/tree/184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be).
The [rows and summaries](../results/depth-eval-fusion/) record scores for every variant.
Each comparison uses the same pixels within a model. Valid pixels and scored frames can differ
between models. Point coverage counts every attempt.

| Model | Scored frames | Valid grid points | Rule | δ1 ↑ | AbsRel ↓ | Frames with δ1 below 0.5 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 8B | 100 | 3,547 / 3,600 | Median | 0.6763 | 0.4140 | 30 |
| 8B | 100 | 3,547 / 3,600 | Weighted | 0.7588 | 0.2837 | 20 |
| 4B | 95 | 3,420 / 3,600 | Median | 0.6230 | 0.4881 | 31 |
| 4B | 95 | 3,420 / 3,600 | Weighted | 0.7472 | 0.2594 | 19 |

Five outdoor frames had no valid 4B points and are excluded from both 4B accuracy rows.
If those count as failures, weighted 4B fails on 24 of 100 images. The weighted correction improved
indoor δ1 from 0.776 to 0.800 for 8B and from 0.752 to 0.806 for 4B. Outdoors the corresponding
changes were 0.576 to 0.718 and 0.479 to 0.683. These results reuse the six scenes that informed
the hypothesis. Validate the constants on new scenes before changing the default.

The 8B weighted correction improved δ1 on 77 frames, hurt 21 and tied on two.
Excluding scene 00022, δ1 rose from 0.786 to 0.808 for 8B and from 0.770 to 0.808 for 4B.
Scene 00019 regressed for both models (8B 0.738 to 0.667, 4B 0.773 to 0.660).
With equal weight per scene, 8B δ1 rose from 0.711 to 0.760 and 4B from 0.683 to 0.752.
On the same 8B frames the simpler guard reached 0.696 overall and outlier rejection alone
reached 0.674. Shrinking uncertain scale corrections toward MoGe contributed the largest gain.
Raw MoGe still has lower outdoor 8B AbsRel (0.371 versus 0.421 weighted).

All 200 rows matched exactly after offline replay. Cached predictions are ignored by Git.
For the full runs we combined the four workers' caches per model under the default settings
for `tests/depth_eval.py --data /opt/dlami/nvme/diode --model 8B --out results/depth-eval-fusion --replay`
and repeated with `--model 4B`. A fresh checkout needs a live run without `--replay` first.

### Speed and coverage

On a second machine we ran the 8B model on one RTX PRO 6000 with MoGe on another.
We chose the middle frame of each scene after sorting filenames, six frames total.
The [chunk comparison](../results/depth-eval-fusion/chunks/) uses median elapsed time for
the FoV and grid calls. The server balances the chunks, so a limit of 16 yields three chunks of 12.

| Chunk limit | Seconds | Valid points / 216 | Median-rule δ1 ↑ | AbsRel ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 36 | 8.57 | 211 | 0.719 | 0.471 |
| 24 | 4.90 | 211 | 0.721 | 0.495 |
| 16 | 3.69 | 204 | 0.729 | 0.489 |
| 8 | 3.50 | 209 | 0.720 | 0.486 |

Smaller chunks reduced latency but changed the predictions. A larger comparison on identical scoring
pixels is needed because changing point coverage changes the evaluation mask.
