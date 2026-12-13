# Test images

## User photograph

The user took [this street photograph](trash_cans.jpeg) of two trash cans at a kerb and supplied it for testing (3024×4032). House numbers on the cans, a door label and two licence plates are blurred, and all metadata (GPS, device, dates) is removed. The unblurred original was deleted; only this copy is kept.

The user took [this kitchen photograph](toast_bread_jam_wine.jpeg) and supplied it for testing. The original JPEG stores 2016×1512 pixels with EXIF orientation 6. The browser and model should both see the toaster and bread upright at 1512×2016.

## scikit-image sample data (BSD-3 repo; image licenses in `skimage/data/README.txt`)

Base URL: `https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/`

| File | Use it for |
|---|---|
| `sk_coffee.png` | the model card's own example: spoon point, cup box, table normals |
| `sk_chelsea.png` | the card's cat example: point to eyes, segment the cat |
| `sk_astronaut.png` | the card's "depth at given points" example |
| `sk_rocket.jpg` | far depth range (launch pad), FoV |
| `sk_motorcycle_left.png`, `sk_motorcycle_right.png` | Middlebury stereo pair (rectified, 741×500): garage scene with depth; the multi-view test in `smoke.sh` and `tests/e2e.py` (a point keeps its row and moves left in the right image) |

## Test clip (made here)

`coffee_pan.mp4`: a 4 s pan over `sk_coffee.png` (400×300, H.264, 10 frames/s, 57 kB), so the cup moves across the
frame. The app samples it as 8 frames (0 to 3.5 s). `tests/e2e.py` tracks the cup in it. Made on the Mac with ffmpeg 9.1:

```bash
ffmpeg -loop 1 -i test-images/sk_coffee.png -t 4 -r 10 -vf "crop=400:300:(iw-ow)*t/4:50" \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an test-images/coffee_pan.mp4
```

## COCO val2017 (Flickr photos; each has its own Creative Commons license, listed in the COCO annotations)

Base URL: `http://images.cocodataset.org/val2017/`

| File | Scene | Use it for |
|---|---|---|
| `coco_000000000139.jpg` | living room with kitchen, person | indoor depth surface, 3D boxes (chairs, TV), normals on floor/walls |
| `coco_000000000632.jpg` | bedroom: bed, dresser, bookshelf | 3D boxes, segmentation, depth |
| `coco_000000006818.jpg` | small bathroom (portrait) | close-range depth, normals on tiles, portrait aspect |
| `coco_000000039769.jpg` | two cats on a blanket, remote | counting, pointing, "where to grasp the remote" |
| `coco_000000001000.jpg` | group on a tennis court | counting people, depth of people |
| `coco_000000002153.jpg` | baseball batter and catcher | pointing, relative distance QA |
| `coco_000000000785.jpg` | skier on a slope | outdoor depth, segmentation |
| `coco_000000005529.jpg` | skier in deep snow (portrait) | outdoor depth, portrait aspect |

The COCO licenses vary per image and some are non-commercial. That is fine for local testing. Check the
license in `annotations/instances_val2017.json` (`images[].license`) before you publish screenshots.

## synthetic_toast.png

Made in this project, no outside assets: `test-images/make_synthetic.py` renders a toaster, two slices of bread and a jar of
strawberry jam on a wooden counter with Three.js 0.170.0 in headless Chrome (procedural textures, fixed random seed), 1200x900 px.
Ground truth printed by the script (depth of each object's bounding-box center along the camera axis):

| Item | hfov / vfov | depth (m) | center (x_norm, y_norm) |
| --- | --- | --- | --- |
| camera | 51.77° / 40° | | |
| toaster | | 0.843 | 0.291, 0.402 |
| bread slice 1 (left) | | 0.627 | 0.512, 0.752 |
| bread slice 2 (right) | | 0.597 | 0.652, 0.753 |
| jam jar | | 0.816 | 0.763, 0.490 |

## photoreal_toast.png

Made in this project, no outside assets: `test-images/make_photoreal.py` renders the same subject with Blender 5.0.1 Cycles
(path tracing, 512 samples, OptiX denoise; about 18 s on one RTX PRO 6000 of gpu-c): oak counter, subway-tile wall, brushed-steel
toaster with real slots, two slices of bread on a ceramic plate, a glass jar of strawberry jam with a gingham lid, window light,
42 mm lens at f/4 focused on the bread, then a slight vignette and sensor grain. 1600x1200 px. Run it on a GPU node with
`env -u LD_LIBRARY_PATH`. Ground truth printed by the script:

| Item | hfov / vfov | depth (m) | center (x_norm, y_norm) |
| --- | --- | --- | --- |
| camera | 46.40° / 35.64° | | |
| toaster | | 0.937 | 0.355, 0.410 |
| bread slice 1 (left) | | 0.743 | 0.468, 0.687 |
| bread slice 2 (right) | | 0.721 | 0.602, 0.686 |
| jam jar | | 0.893 | 0.800, 0.482 |

Molmo3-8B on 2026-12-07: a 4x4 depth grid gave 16 of 16 depths (0 of 16 on `synthetic_toast.png`), but depth at the four
object centers and "Depth of object" still gave no depth (valid flag 0). FoV estimate: 55.32° x 42.92°.

## Landmark photographs bundled with the app

All three photos are Wikimedia Commons 1280 px previews. Their file pages identify each photo
as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The previews are stored unchanged
under `static/examples/` so loading an example does not contact Wikimedia.

| Photo | Photographer | File page |
| --- | --- | --- |
| [Notre-Dame 1](../static/examples/notre-dame-1.jpg) | fotokoci | [West facade of Notre-Dame de Paris, 25 September 2013](https://commons.wikimedia.org/wiki/File:West_facade_of_Notre-Dame_de_Paris,_25_September_2013.jpg) |
| [Notre-Dame 2](../static/examples/notre-dame-2.jpg) | Gary Todd | [Cathedral Notre Dame de Paris, 2016](https://commons.wikimedia.org/wiki/File:Cathedral_Notre_Dame_de_Paris_%2828036445120%29.jpg) |
| [Florence Cathedral](../static/examples/duomo.jpg) | Jebulon | [Façade cathédrale Florence, 2011](https://commons.wikimedia.org/wiki/File:Fa%C3%A7ade_cath%C3%A9drale_Florence.jpg) |

The two Paris photographs predate the 2019 fire. Only their overlapping features contribute to
reconstruction. The Florence façade is a separate single-image example. The optional Sceaux
collection has different licensing, described in the [README](../README.md#château-de-sceaux-example).
