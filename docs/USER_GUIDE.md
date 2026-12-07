# Molmo3 3D Explorer: user guide

Last updated: 2026-12-07

This guide tells you how to use the app, with examples. Every example result comes from a recorded run on spark3 (`results/*.json` or the browser test), unless the example says otherwise. For install details, the API and the full reference, see [`docs/index.html`](index.html).

## Contents

1. [Start the app](#1-start-the-app)
2. [The screen](#2-the-screen)
3. [The basic workflow](#3-the-basic-workflow)
4. [Examples](#4-examples)
5. [Compare the 4B and 8B models](#5-compare-the-4b-and-8b-models)
6. [Tips](#6-tips)
7. [If something goes wrong](#7-if-something-goes-wrong)

## 1. Start the app

The server runs on the GPU node `spark3`. Your workstation opens the app through an SSH tunnel.

1. Start the server on spark3 (README, section "GPU node (spark3)").
2. Wait for the log line `loaded in <N>s` in `logs/server.log`.
3. On the workstation, start the tunnel:
   ```bash
   ssh -N -L 8000:127.0.0.1:8000 spark3
   ```
4. Open http://127.0.0.1:8000 in the browser.

To stop: press Ctrl-C in the tunnel terminal, then run `ssh spark3 tmux kill-session -t molmo3`.

## 2. The screen

![The app after "Segment" for cup on sk_coffee.png: the sidebar at left, the 3D scene with the camera, frustum and depth surface at right.](images/guide-segment.jpg)

*Figure 1. The app after "Segment" for `cup`. Sidebar at left, 3D scene at right.*

| Part | Use |
| --- | --- |
| **Choose Files** | Upload 1 to 5 images, or one video. The number field next to it sets the video frame limit (2 to 128, default 32). |
| **Preview** | The selected image. Click it to add points (white crosses). The results show on it too. |
| **Clear points / Clear results** | Remove your clicks, or the last answer. |
| **Model** | `8B` (default) or `4B`. The server loads 4B on its first use. |
| **Task** | The job for the model (see [examples](#4-examples)). |
| **Object / question** | The text that goes into the prompt, for example `cup`. |
| **Prompt** | The exact text sent to the model. You can edit it before you run it. |
| **Run task** | Send the request. The status line shows the time, model and tokens. |
| **Depth grid / Detect depth** | Ask the model for depth at an N×N grid of points. The app builds a 3D surface from them. |
| **Toolbar** | **2D image** / **3D scene** toggle, **Camera view**, **Overview**, **Wireframe**, **Hide surface**. |
| **Answer box** (below the 3D scene) | The model text and one line per result. Click **Raw JSON** for the full answer. |

Colors in the 3D scene: white = camera and frustum, green dots = depth samples, yellow = rays, colored spheres = grounded points, cyan arrows = surface normals, orange = 3D boxes, magenta = paths.

## 3. The basic workflow

1. Upload an image.
2. Select the model.
3. Optional: set the depth grid to 6 and click **Detect depth**. With the depth surface, the app places points at their 3D distance and writes a distance label next to them.
4. Select a task.
5. Type the object or the question.
6. Examine the prompt.
7. Click **Run task**.
8. Read the answer box. Turn the 3D scene with the mouse, or click **2D image** to see the results on the picture.

Detect depth is slow on spark3: about 1.1 s per grid point with 8B, 0.7 s with 4B. A 6×6 grid took 42 s with 8B. The grid can be 2 to 32. The server runs a large grid as batched chunks of up to 36 points: on gc6, a 16×16 grid (256 points) took 12 s and a 32×32 grid (1024 points) took 39 s. While it runs, a progress bar below the status fills, and the status counts the points:

![The depth controls during Detect depth: the status reads "Detecting depth: 17 of 36 points…" above a half-full blue progress bar.](images/depth-progress.jpg)

*Figure 1a. Detect depth with a 6×6 grid, about half done.*

## 4. Examples

All single-image examples use `test-images/sk_coffee.png` (a red cup and saucer with a spoon, 600×400 px) and the 8B model.

### 4.1 Describe the image

- **Task:** Caption. No text needed.
- **Prompt:** `Describe this image.`
- **Result** (15.1 s, 156 tokens): "This image captures a close-up of a small, red coffee cup with a white interior, sitting on a matching red saucer. … A silver spoon rests on the saucer to the right of the cup. …"

### 4.2 Point to an object

- **Task:** Point. **Object:** `spoon`.
- **Prompt:** `Point to the spoon.`
- **Result** (1.7 s): one point at x 0.61, y 0.71 (fractions of the image width and height). It shows as a colored dot on the image and a sphere in the 3D scene. After Detect depth, the dot has a label such as `~0.61 m`.

### 4.3 Count objects

- **Task:** Count. **Object:** `cups`.
- **Result** (2.6 s): "Counting the cups shows a total of 1." One point marks each counted object.

### 4.4 Segment an object

- **Task:** Segment. **Object:** `cup`.
- **Result** (1.5 s): a colored mask over the cup on the image (Figure 1). The mask also colors the 3D view of the image plane.

### 4.5 How far is an object?

- **Task:** Depth of object. **Object:** `spoon`.
- **Prompt:** `Point to the spoon and tell me how far each is from the camera.`
- **Result** (2.7 s): the spoon at **0.95 m**. The label `0.95 m` (no `~`) shows that the model gave this value. A label with `~` is an estimate from the depth surface.

The distance is the depth along the camera axis, not the straight-line distance.

### 4.6 Depth or surface direction at your own points

1. Click **Detect depth** first, so that the 3D scene has a surface.
2. Click two places on the preview, for example the saucer and the cup. Two white crosses show.
3. Select **Normals at clicked points** (or **Depth at clicked points**).
4. Click **Run task**.

**Result** (5.9 s, 62 tokens): two cyan arrows in the 3D scene, one for each click (Figure 2).

![Normals at two clicked points: two cyan arrows on the depth surface, with distance labels at the clicks on the preview.](images/guide-normalPts.jpg)

*Figure 2. "Normals at clicked points" with two clicks. The arrows show the surface direction at each click.*

For a whole object, use **Surface normals of object**. For `table`, the model gave the normal (0.06, −0.56, −0.83) in the camera frame (x right, y down, z forward): the table faces up and toward the camera.

### 4.7 3D box around an object

1. Click **Detect depth**. This also gets the camera field of view (FoV).
2. Select **3D bounding boxes**. Type `cup`.
3. Examine the prompt. The app adds the known FoV: `Find the 3D boxes for cup, vfov=26.48 and hfov=38.93.`
4. Click **Run task**.
5. Click **Overview** to see the box from outside.
6. Click **2D image** to see the box edges on the photo.

**Result:** an orange box, center at **1.80 m**, size 0.55 × 0.35 × 0.56 m. See Figures 3 and 4 in [`docs/index.html`](index.html#use-2d).

Without a known FoV, the model uses its own camera (55.4° wide) and puts the cup at 1.06 m. The FoV changes the box distance, so get the FoV first.

### 4.8 Camera field of view

- **Task:** Camera field of view.
- **Result** (2.1 s): hfov 38.93°, vfov 26.48°. The app keeps this FoV for the image and uses it for all 3D placement.

### 4.9 Where to grasp

- **Task:** Affordance. **Object:** `cup`.
- **Prompt:** `Point to where I should grasp the cup.`
- **Result** (2.3 s): one point at x 0.37, y 0.67.

### 4.10 Step-by-step instructions (DoPoints)

- **Task:** DoPoints. **Object:** `put the spoon in the cup`.
- **Result** (8.2 s): two steps, each with a point:
  1. "Grasp the handle of the spoon resting on the saucer."
  2. "Place the spoon into the coffee cup."

A magenta line joins the steps in the 2D view and in the 3D scene. See Figure 5 in [`docs/index.html`](index.html#use-scene).

### 4.11 Ask a spatial question

- **Task:** Spatial QA (or Question answering). **Question:** for example `Which is closer to the camera, the spoon or the cup?`
- **Result:** text. This example has no recorded answer.

### 4.12 Find one point in several views

Use `test-images/sk_motorcycle_left.png` and `sk_motorcycle_right.png` (a stereo pair).

1. Click **Choose Files**.
2. Select the two images together. The first file is image 1. The status shows `2 images loaded.`
3. Select **Multi-view point**.
4. Click the headlight on the preview of image 1.
5. Click **Run task**.
6. In the view list above the preview, select `Image 2 of 2`. The 2D view opens.

**Result** (3.7 s): the click at (0.725, 0.31) in image 1 became (0.652, 0.31) in image 2: the same row, 54 px to the left. See Figure 6 in [`docs/index.html`](index.html#use-views).

Only image 1 has a 3D scene. Other images show in the 2D view only.

### 4.13 Track an object in a video

Use `test-images/coffee_pan.mp4` (a 4 s pan over the coffee image).

1. Set the frame limit to 8.
2. Click **Choose Files** and select the video. The status shows `8 video frames loaded.`
3. Select **Video: track**. Type `cup`.
4. Click **Run task**.
5. Select a frame in the view list.

**Result** (4.2 s): a path that follows the cup over the frames, and a dot on the cup in the selected frame. See Figure 7 in [`docs/index.html`](index.html#use-video).

**Video: describe** gives a text description of the clip (19.7 s for 8 frames).

The browser samples one frame each 0.5 s. A video has no 3D scene and no masks.

## 5. Compare the 4B and 8B models

The app keeps the FoV, depth and last answer when you change the model. Thus you can run one task on both models.

1. Run a task with `8B`.
2. Select `4B`.
3. Click **Run task** again. The first 4B request loads the model (about 2 to 23 s).

Recorded differences on `sk_coffee.png`:

| Quantity | 8B | 4B |
| --- | --- | --- |
| Field of view (°) | 38.93 × 26.48 | 44.97 × 30.67 |
| Depth of the spoon (m) | 0.95 | 0.45 |
| Cup box center, own camera (m) | 1.06 | 1.09 |
| Multi-view point in image 2 | 0.652, 0.31 | 0.652, 0.31 |

4B takes about 0.6 to 0.7 of the 8B time. Nobody measured which model is nearer to the truth. To compare depth, run **Detect depth** again after you change the model.

## 6. Tips

- Use a small depth grid first (4 to 6). Each point costs about 1 s.
- Get the FoV (Detect depth or Camera field of view) before 3D boxes.
- **Camera view** lines up the 3D scene with the photo. **Overview** shows the scene from outside. Drag to turn, scroll to zoom.
- **Wireframe** shows the triangle grid of the depth surface. Use it to check where points and boxes sit.
- You can edit the prompt. `{points}` marks where your clicks go.
- Many short answers take 1 to 3 s on spark3. A caption takes about 15 s.
- One request runs at a time. A second request waits for the first.

## 7. If something goes wrong

| What you see | Do this |
| --- | --- |
| "Upload an image first." | Upload an image. |
| "Click the image to add points first." | Click the preview, then run the task again. |
| "Choose at most 5 images." | Select 1 to 5 images. |
| "Upload 2 to 5 images first." | Multi-view point needs 2 or more images, not a video. |
| "The browser cannot play this video." | Convert the video to MP4 (H.264). |
| No result shows after a video or multi-view task | Select the frame or image named in the answer box. |
| A point has no distance label | Run Detect depth, or use "Depth of object". |
| The answer starts with "Assumed FoV" | Run "Camera field of view". Examine Raw JSON. |
| A new button or task is missing | spark3 serves an old copy of the app. Copy the project again and reload. |
| "Connection refused" | Start the tunnel. Examine `logs/server.log` on spark3. |
| Blank 3D scene | The browser cannot reach `cdn.jsdelivr.net` (Three.js). |

For the full list, see [Troubleshooting](index.html#troubleshooting).
