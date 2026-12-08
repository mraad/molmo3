# Literature review: from Molmo3 depth points to dense depth and splats

Review date: 2026-12-08. Scope: work that could improve the path "Molmo3 depth at N×N points → IDW → mesh or splats".

## Summary

- Dense single-image depth models give sharp shape but often the wrong absolute scale.
- Molmo3 gives metric depth, but only at the grid points. IDW between them has no edges, so the mesh and splats form a "rubber sheet" at object edges.
- The two are complementary: use a dense model for the shape and Molmo3's points for the scale.

Papers marked *(title only)* were seen only as a title or in a reference list. Their content is not checked.

## 1. Dense depth from one image (could replace IDW)

| Work | Finding |
| --- | --- |
| Jetson AGX Orin depth benchmark ([arXiv 2610.27199](https://arxiv.org/abs/2610.27199v1)) | Depth Anything 3 Metric-L: best monocular speed/accuracy (about 12% AbsRel in 33 ms with the true focal length). MoGe-2: best shape after an oracle rescale (3.8% vs 6.0% for Depth Anything 3). Monocular models have 17–46% flying pixels, against 2–9% for learned stereo. |
| "What the Averages Hide" ([arXiv 2611.20518](https://arxiv.org/abs/2611.20518)) | Metric depth models fail in everyday scenes mostly on scale. Apollo-Spatial-VLM `eval/README.md` applies its definitions to DIODE. |
| Apollo-Spatial-VLM `eval/README.md` (our own, DIODE val, 771 frames) | MoGe-3 ViT-L: δ1 0.53, scale 0.91. DA3METRIC-LARGE: δ1 0.12, scale 0.72. MoGe-3 also has the better shape (aligned AbsRel 0.216 vs 0.303). |

## 2. Dense depth from a few metric points (depth completion)

These take sparse metric points as input, which is what Molmo3 gives.

| Work | Idea |
| --- | --- |
| Prior Depth Anything, ICLR 2026 ([arXiv 2505.10565](https://arxiv.org/abs/2505.10565v1), [project](https://prior-depth-anything.github.io)) | Any incomplete metric prior (sparse points, low resolution, holes). Tested down to 100 points. Our 32×32 grid gives 1,024. |
| Any2Full, ECCV 2026 ([arXiv 2603.05711](https://arxiv.org/pdf/2603.05711), [code](https://github.com/zhiyuandaily/Any2Full)) | Sparse depth as a scale prompt to a monocular model, in one stage, for any density. |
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

- [Molmo3 model card](https://huggingface.co/allenai/Molmo3-4B): claims to beat frontier models on 3D perception (Ai2's claim).
- "Seeing Is Not Measuring" ([arXiv 2609.29073](https://arxiv.org/pdf/2609.29073)) *(title only)* and [M3SunAgent](https://arxiv.org/pdf/2610.07982) *(title only)*: a VLM calls a depth tool instead of estimating depth itself.
- "Where Do VLMs Fail at 3D Reasoning?" ([arXiv 2610.39639](https://arxiv.org/pdf/2610.39639)) *(title only)*.
- DepthEvidence ([arXiv 2609.31103](https://arxiv.org/pdf/2609.31103)) *(title only)*.

## 5. Next steps, in order

1. **Measure.** On a seeded DIODE val subset (dense laser ground truth), score Molmo3 6×6 + IDW, MoGe-3 L alone, MoGe-3 L scaled to Molmo3's points, and an oracle rescale. Done: section 6.
2. **Scale a dense model to Molmo3's points in the app.** One scale factor s = median(Molmo3 depth / MoGe depth) at the grid points, then the mesh and splats sample the scaled dense map instead of IDW. Done: the app does this when `moge_server.py` runs.
3. **Depth completion** (Prior Depth Anything or Any2Full) if one scale factor is not enough.
4. **Molmo3 results inside SHARP splats**, through SHARP's `.ply`; also a cross-check of the two models' scales.
5. **Tune the splat depth-break cut** (`SPLAT_MAX_STRETCH`, now 5; try 8–10).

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

## Limits

- Several papers were seen by title only (marked above).
- Licenses and code release of Prior Depth Anything and Any2Full were not checked.
- The MoGe-2 and MoGe-3 numbers come from different benchmarks and are not comparable.
