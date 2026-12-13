# Molmo3 3D Explorer: user guide

Last updated: 2026-12-08

This guide tells you how to use the app, with examples. Every example result comes from a recorded run on spark-c (`results/*.json` or the browser test), unless the example says otherwise. For install details, the API and the full reference, see [`docs/index.html`](index.html).

For sharper depth with the optional dense depth server, see [Dense depth and splats](DENSE_DEPTH.md). For the phone photograph, use [Check toaster instructions on a phone photo](PHONE_PHOTO.md). It includes the reference procedure, the orientation check, and the measured results from both checkpoints.

## Contents

1. [Start the app](#1-start-the-app)
2. [The screen](#2-the-screen) · [All 18 tasks](#choose-a-task) · [View controls](#choose-a-view) · [Upload controls](#manage-an-upload)
3. [The basic workflow](#3-the-basic-workflow)
4. [Examples](#4-examples) · [Trajectory](#414-predict-a-trajectory) · [Read the response](#415-read-the-response)
5. [Compare the 4B and 8B models](#5-compare-the-4b-and-8b-models)
6. [Tips](#6-tips)
7. [If something goes wrong](#7-if-something-goes-wrong)

## 1. Start the app

The server runs on the GPU node `spark-c`. Your workstation opens the app through an SSH tunnel.

1. Start the server on spark-c (README, section "GPU node (spark-c)").
2. Wait for the log line `loaded in <N>s` in `logs/server.log`.
3. On the workstation, start the tunnel:
   ```bash
   ssh -N -L 8000:127.0.0.1:8000 spark-c
   ```
4. Open http://127.0.0.1:8000 in the browser.

To stop the session:

1. Press Ctrl-C in the tunnel terminal.
2. Run `ssh spark-c tmux send-keys -t molmo3: C-c` on the workstation.

## 2. The screen

<img src="images/guide-segment.jpg" width="680" alt="The app after 'Segment' for cup on sk_coffee.png: the sidebar at left, the 3D scene with the camera, frustum and depth surface at right.">

*Figure 1. The app after "Segment" for `cup`. Sidebar at left, 3D scene at right.*

| Part | Use |
| --- | --- |
| **Choose Files** | Upload 1 to 7 images, or one video. The number field next to it sets the video frame limit (2 to 128, default 32). |
| **Preview** | The selected image. Click it to add points (white crosses). The results show on it too. |
| **Clear points / Clear results** | Remove your clicks, or the last answer. |
| **Model** | `8B` (default) or `4B`. The server loads 4B on its first use. |
| **Task** | The job for the model (see [examples](#4-examples)). |
| **Object / question** | The text that goes into the prompt, for example `cup`. |
| **Prompt** | The exact text sent to the model. You can edit it before you run it. |
| **Run task** | Send the request. The status line shows the time, model and tokens. |
| **Depth grid / Detect depth** | Ask the model for depth at an N×N grid of points. The app builds a 3D surface from them. |
| **Toolbar** | **2D image** / **3D scene** toggle, **Camera view**, **Overview**, **Wireframe**, **Hide surface**. |
| **Answer box** (in the sidebar) | The formatted model answer and one line per result. A colored dot links a grounded phrase to its image marker. Open **Raw JSON** for the response fields. |

Colors in the 3D scene: white = camera and frustum, green dots = depth samples, yellow = rays, colored spheres = grounded points, cyan arrows = surface normals, orange = 3D boxes, magenta = paths.

### Choose a task

Select the row that describes the result you need. Enter the example text in **Object / question**. A dash means the preset supplies the full prompt.

| Task in the menu | Example text | Input and result |
| --- | --- | --- |
| Caption | — | Upload a photo for a description of the scene. |
| Question answering | What is on the plate? | Ask a free-text question about the upload. Each request starts a new conversation. |
| Point | cats | A colored dot marks each returned location. A single phrase can refer to several dots of the same color. |
| Count | cups | The answer gives a count. Check any returned points against the visible objects. |
| Segment | cup | A tinted mask covers the predicted region on its associated image. |
| Depth of object (3D points) | spoon | Each valid result gives a location and its depth in meters along the camera axis. |
| Surface normals of object | table | Each valid result gives a surface direction at a predicted location. A cyan arrow shows the direction in the 3D scene. |
| 3D bounding boxes | cup | Image 1 shows the box center, dimensions, and orientation in 3D. The 2D view shows its projected edges when all corners are in front of the camera. |
| Camera field of view | — | The answer gives horizontal and vertical angles in degrees. The first accepted pair sets the scene camera for the upload. |
| Depth at clicked points | — | Click the preview at the desired locations. Read the valid depths at the returned coordinates. |
| Normals at clicked points | — | Click the preview at the desired locations. Read the normal vectors or inspect the arrows on image 1. |
| Affordance (where to grasp) | cup | The model predicts a place to grasp the object. Check the marker on the photo. |
| Trajectory (optionally click start and destination) | move the spoon handle to the center of the cup | Use one image. The result is an ordered path. Section 4.14 gives the procedure. |
| DoPoints (step-by-step with points) | load the bread into the toaster | Each grounded phrase links to a numbered location. A step can also have a predicted motion direction. |
| Spatial QA | Which object is closer to the camera? | Ask about position, distance, or a spatial relationship. The preset sends the question as entered. |
| Multi-view point (2–7 images; click a point in image 1) | — | Upload views of one scene. Click the reference point on image 1. Inspect its predicted position or visibility in each view. |
| Video: describe | — | Upload one video. The model describes the sampled frames. |
| Video: track | cup | Upload one video. Each tracked object has a path through its sampled positions. The selected frame shows its corresponding point. |

### Choose a view

| Control | Effect |
| --- | --- |
| Image or frame list | Select a view above the preview. Each click belongs to the selected image or frame. Selecting a later image opens the 2D view. |
| **2D image** | Show the selected image at large scale with its points, labels, masks, and paths. Add input points on the sidebar preview. |
| **3D scene** | Return to image 1 and its camera. Later images and video frames have 2D result overlays. |
| **Camera view** | Move the scene viewpoint to the model camera. Use this view to check alignment with the photo. |
| **Overview** | Move the viewpoint outside the camera frustum. Drag to orbit. Use the scroll wheel to zoom. |
| **Wireframe** | Toggle the triangle edges of the depth mesh. Generate a depth surface first. |
| **Hide surface** / **Show surface** | Toggle the depth surface and its sample markers. The result objects remain available for inspection. |

### Manage an upload

- A new upload clears input clicks, previous results, depth samples, and camera calibration. The scene starts with an assumed horizontal field of view of 60 degrees.
- **Clear points** removes all input clicks, including clicks on other views. **Clear results** removes the displayed model answer, result objects, and masks. The current image, clicks, and depth surface remain available. **Raw JSON** retains the last server response.
- Changing **Task** or **Object / question** rebuilds the prompt. Make manual edits in **Prompt sent to the model (editable)** after you set those controls. Keep the literal `{points}` where a custom prompt needs clicked locations.
- The server applies a phone photo's EXIF orientation before inference. Coordinates refer to the upright image. Earlier answers in an open tab retain their original coordinates until you run the task again.
- Each uploaded file can contain up to 25 million pixels and 32 MiB. A request can contain up to 64 million pixels and 256 MiB in total. For video, these limits apply to the sampled JPEG frames sent by the browser.

## 3. The basic workflow

1. Upload an image.
2. Select the model.
3. Select a task.
4. Enter the object name or the question.
5. Check the prompt.
6. Click **Run task**.
7. Read the answer box.
8. Click **2D image** to inspect the points on the photograph.

For a single photo, **Trim bottom (%)** excludes a horizontal strip from the preview and all model inputs. For the Florence Duomo crowd, enter **12**, click **Apply**, then use the default **8×8** grid for **Detect depth**. Each change starts from the original photo and clears points and results. Apply **0** to restore the full photo. Cropping shifts the center of the frame and can change camera and depth estimates.

For an optional depth surface:

1. Set **Depth grid** to 6.
2. Click **Detect depth**.

The app interpolates valid samples. Cells with invalid or missing samples remain empty. If the dense depth server runs, the surface comes from a dense depth map scaled to the samples instead, and the last line of the answer says "Surface: MoGe-3 L dense depth × s". See [Dense depth and splats](DENSE_DEPTH.md).

Detect depth is slow on spark-c: about 1.1 s per grid point with 8B, 0.7 s with 4B. A 6×6 grid took 42 s with 8B. The default grid is 8×8. The range is 2×2 to 32×32. The progress count is an estimate. The final count includes only valid depth samples. The server runs a large grid as batched chunks of up to 36 points: on gpu-c, a 16×16 grid (256 points) took 12 s and a 32×32 grid (1024 points) took 39 s. While it runs, a progress bar below the status fills, and the status counts the points:

<img src="images/depth-progress.jpg" width="420" alt="The depth controls during Detect depth: the status reads 'Detecting depth: 17 of 36 points…' above a half-full blue progress bar.">

*Figure 1a. Detect depth with a 6×6 grid, about half done.*

## 4. Examples

The following coffee examples use `test-images/sk_coffee.png` (a red cup and saucer with a spoon, 600×400 px) and the 8B model.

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

<img src="images/guide-normalPts.jpg" width="680" alt="Normals at two clicked points: two cyan arrows on the depth surface, with distance labels at the clicks on the preview.">

*Figure 2. "Normals at clicked points" with two clicks. The arrows show the surface direction at each click.*

For a whole object, use **Surface normals of object**. For `table`, the model gave the normal (0.06, −0.56, −0.83) in the camera frame (x right, y down, z forward): the table faces up and toward the camera.

### 4.7 3D box around an object

1. Click **Detect depth**. This also gets the camera field of view (FoV).
2. Select **3D bounding boxes**.
3. Enter `cup` in **Object / question**.
4. Examine the prompt. The app adds the known FoV: `Find the 3D boxes for cup, vfov=26.48 and hfov=38.93.`
5. Click **Run task**.
6. Click **Overview** to see the box from outside.
7. Click **2D image** to see the box edges on the photo.

**Result:** an orange box, center at **1.80 m**, size 0.55 × 0.35 × 0.56 m. See Figures 3 and 4 in [`docs/index.html`](index.html#use-2d).

Without a known FoV, the model uses its own camera (55.4° wide) and puts the cup at 1.06 m. The FoV changes the box distance, so get the FoV first.

A street example with two trash cans about 10 m away: [Dense depth and splats, 5.5](DENSE_DEPTH.md#55-street-photo-find-the-trash-cans-and-their-distance).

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

The preview numbers the steps. A magenta 3D arrow shows the predicted direction when the model supplies one.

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

The original depth surface belongs to image 1. To build a shared sparse 3D scene from overlapping photos,
choose **Reconstruct views**, then **Estimate scale**. Gold marks the first camera and blue marks the
other cameras. The estimated distance between the first and last cameras depends on model predictions.
Try **Notre-Dame · 2 views** with the bundled CC0 photos. On the Mac the two photos produced
1,143 retained points with 0.33 px mean reprojection error. Molmo3-8B supplied seven depth matches.
The 6.37 m estimate below has no surveyed reference. The photos overlap on only part of the façade.
Use **Florence Duomo** for a separate single-image example.

<img src="images/notre-dame-metric.png" width="780" alt="Notre-Dame example with a sparse façade point cloud and two camera frusta">

[Photo credits](../test-images/SOURCES.md#landmark-photographs-bundled-with-the-app) ·
[Seven-view castle walkthrough](../README.md#château-de-sceaux-example)

### 4.13 Track an object in a video

Use `test-images/coffee_pan.mp4` (a 4 s pan over the coffee image).

1. Set the frame limit to 8.
2. Click **Choose Files**.
3. Select the video. The status shows `8 video frames loaded.`
4. Select **Video: track**.
5. Enter `cup` in **Object / question**.
6. Click **Run task**.
7. Select a frame in the view list.

**Result** (4.2 s): a path that follows the cup over the frames, and a dot on the cup in the selected frame. See Figure 7 in [`docs/index.html`](index.html#use-video).

**Video: describe** gives a text description of the clip (19.7 s for 8 frames).

The browser samples one frame each 0.5 s for short clips. When the clip exceeds the frame limit, the browser spaces the samples evenly over its duration. The maximum frame width is 640 pixels. Set the frame limit before upload. Each tracked path connects observed positions in time order. The model can miss motion between frames.

### 4.14 Predict a trajectory

Use one still image. The coffee example uses the spoon handle as the start and the cup center as the destination.

1. Upload `test-images/sk_coffee.png`.
2. Select **Trajectory (optionally click start and destination)**.
3. Enter `move the tip of the spoon handle to the center of the coffee cup` in **Object / question**.
4. Click **Clear points**.
5. Click the spoon handle in the preview.
6. Click the cup center in the preview.
7. Click **Run task**.
8. Click **2D image** if the large view shows the 3D scene.
9. Inspect the intermediate waypoints.

For a path without specified endpoints, omit steps 5 and 6. The preset requests five ordered waypoints on a 0–1000 scale. The app accepts a moving sequence in a valid coordinate array or an ordered point result. With two clicks, the app also checks each predicted endpoint against its click. The tolerance is 0.05 in normalized image coordinates. The model can meet both endpoint checks and still predict a poor route. If the status reports **No moving trajectory matching the request**, open **Raw JSON** to inspect the response.

### 4.15 Read the response

The answer box renders Markdown lists, emphasis, and headings. A colored dot beside a Point or DoPoints phrase matches the color of its image markers. DoPoints numbers the steps. A magenta arrow indicates a valid motion direction. Step order alone supplies no trajectory.

<img src="images/phone-toaster-spark-c.jpg" width="680" alt="Numbered DoPoints results on the upright toaster photograph in the large 2D view.">

*Figure 3. Both spark-c models marked the silver knob for the final toaster instruction. The black lever above it starts the toaster. Matching colors establish the link between text and image. Verify each location visually.*

Open **Raw JSON** to inspect the last response. The app replaces the encoded mask image with `[png]` in this display.

| Field | How to read it |
| --- | --- |
| `model`, `prompt` | Identify the checkpoint and request. A task can add known camera angles or encode clicked points in the prompt. |
| `text`, `multi_modal` | Read the original text and the structured results. A grounding ID links a tagged phrase to its result. |
| `image_size` | Width and height of the first image in display orientation. The phone example gives `[1512, 2016]`. |
| `x_norm`, `y_norm` | Fractions of the displayed width and height, measured from the top left. Use the returned position to match a depth sample to its image location. |
| `mm_ix`, `time`, `object_id` | Image index starting at 0, video time in seconds, and tracked object identifier, when present. The screen labels the first image **Image 1**. |
| `seconds`, `new_tokens`, `chunks` | Generation time, generation steps, and number of batch chunks. For a batched depth request, the token count measures the longest answer. |

For direct access, `POST /api/generate` accepts multipart uploads and an editable prompt. `GET /api/progress` returns the current or last generation count. See the [API fields and request examples](../README.md#api) and the [illustrated phone procedure](PHONE_PHOTO.md).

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

On spark-c, 4B typically takes about 0.6 to 0.7 of the 8B time. Nobody measured which model is nearer to the truth. To compare depth, run **Detect depth** again after you change the model.

## 6. Tips

- Use a small depth grid first (4 to 6). Each point costs about 1 s.
- Get the FoV (Detect depth or Camera field of view) before 3D boxes.
- **Camera view** lines up the 3D scene with the photo. **Overview** shows the scene from outside. Drag to turn, scroll to zoom.
- **Wireframe** shows the triangle grid of the depth surface. Use it to check where points and boxes sit.
- You can edit the prompt. `{points}` marks where your clicks go.
- Many short answers take 1 to 3 s on spark-c. A caption takes about 15 s.
- One request runs at a time. A second request waits for the first.

## 7. If something goes wrong

| What you see | Do this |
| --- | --- |
| "Upload an image first." | Upload an image. |
| "Click the image to add points first." | Click the preview, then run the task again. |
| "Choose at most 7 images." | Select 1 to 7 images. |
| "Upload 2 to 7 images first." | Multi-view point needs 2 or more images, not a video. |
| "The browser cannot play this video." | Convert the video to MP4 (H.264). |
| No result shows after a video or multi-view task | Select the frame or image named in the answer box. |
| A point has no distance label | Run Detect depth, or use "Depth of object". |
| The answer starts with "Assumed FoV" | Run "Camera field of view". Examine Raw JSON. |
| A new button or task is missing | spark-c serves an old copy of the app. Copy the project again and reload. |
| "Connection refused" | Start the tunnel. Examine `logs/server.log` on spark-c. |
| Blank 3D scene | The browser cannot reach `cdn.jsdelivr.net` (Three.js). |

For the full list, see [Troubleshooting](index.html#troubleshooting).
