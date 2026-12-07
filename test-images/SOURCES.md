# Test images

All downloaded from stable public URLs. The captions are Molmo3-8B's own one-sentence descriptions.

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
