#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["playwright"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Browser test of the 3D app against a running server (uses the installed Google Chrome).

    tests/e2e.py [IMAGE] [--model 8B|4B] [--shots DIR]

Uploads the image, runs depth, 3D boxes (also in the 2D view), object depth, segmentation, normals at clicked points and DoPoints,
checks each result reached the scene and the distance labels, then tracks a point over the stereo pair (multi-view) and
an object over the test clip (video), and saves screenshots.
"""
import argparse, glob, os, re
from playwright.sync_api import sync_playwright

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMAGES = os.path.join(ROOT, "test-images")
ap = argparse.ArgumentParser()
ap.add_argument("image", nargs="?", default=os.path.join(IMAGES, "sk_coffee.png"))
ap.add_argument("--model", default="8B", help="the #model option to test")
ap.add_argument("--shots", help="default: results/shots, or results/MODEL/shots for another model")
ap.add_argument("--url", default="http://127.0.0.1:8000/")
a = ap.parse_args()
a.shots = a.shots or os.path.join(ROOT, "results", *([] if a.model == "8B" else [a.model]), "shots")
os.makedirs(a.shots, exist_ok=True)
DONE = "s => { const t = document.getElementById('status'); return t.textContent.startsWith(s) || t.dataset.error === '1'; }"
COUNT = "type => { let n = 0; app.scene.traverse(o => { if (o.type === type) n++; }); return n; }"
# First result sphere vs the IDW depth at its pixel (points without their own depth sit on the surface).
ON_SURFACE = """() => { const c = app.state.doc.multi_modal.find(e => e.type === 'points').coordinates[0];
  const p = app.results.children.find(o => o.geometry?.type === 'SphereGeometry').position;
  return Math.abs(p.z + app.depthAt(c.x_norm, c.y_norm)); }"""
# Project the drawn box center back through the camera; it must land on the model's center_2d_norm.
BOX_REPROJ = """() => { const s = app.state, b = s.doc.multi_modal.find(e => e.type === 'bounding_boxes_3d').coordinates[0];
  const p = app.results.children.find(o => o.type === 'LineSegments').position, r = Math.PI / 360;
  return [0.5 + p.x / -p.z / (2 * Math.tan(s.hfov * r)) - b.center_2d_norm[0],
          0.5 - p.y / -p.z / (2 * Math.tan(s.vfov * r)) - b.center_2d_norm[1]]; }"""
FLAT_BOX = """() => !document.getElementById('flat').hidden && document.getElementById('flat').width > 0
  && app.state.overlays.some(o => o.kind === 'segs' && o.pts.length === 24)"""
# Distance labels of the point overlays on the image, e.g. ["0.95 m"] (model depth) or ["~1.02 m"] (depth surface).
LABELS = "() => app.state.overlays.filter(o => o.kind === 'pt').map(o => o.label ?? '')"
# Image or frame indexes that have a point overlay.
VIEWS = "() => [...new Set(app.state.overlays.filter(o => o.kind === 'pt').map(o => o.view))].sort((a, b) => a - b)"
errs = []

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(a.url)
    pg.select_option("#model", a.model)

    def upload(*paths):
        pg.set_input_files("#file", list(paths))
        pg.wait_for_function("document.getElementById('status').textContent.includes('loaded')")

    pg.set_input_files("#file", sorted(glob.glob(os.path.join(IMAGES, "coco_*.jpg")))[:6])  # one more than the limit
    pg.wait_for_function(DONE, arg="never")
    assert "at most 5" in pg.inner_text("#status"), "6 images were not refused"
    upload(a.image)

    def click_at(u, v):  # a click on the preview at normalized image coordinates
        bb = pg.locator("#preview").bounding_box()
        pg.locator("#preview").click(position={"x": bb["width"] * u, "y": bb["height"] * v})

    def run(task, query=None, done="Done", expect=None):
        if task:
            pg.select_option("#task", task)
        if query:
            pg.fill("#query", query)  # fill() fires the input event
        pg.click("#run" if task else "#depth")
        pg.wait_for_function(DONE, arg=done, timeout=600000)
        status = pg.inner_text("#status")
        assert status.startswith(done), f"{task}: {status}"
        answer = pg.inner_text("#answer")
        print(f"{task or 'depth':10s} {status} | {answer[:150]!r}")
        assert expect is None or re.search(expect, answer, re.M), f"{task}: {expect!r} not in {answer!r}"
        assert not task or pg.evaluate("app.state.doc.model") == a.model, "the answer is not from the selected model"
        shot(task or "depth")

    def shot(name):
        pg.wait_for_timeout(800)
        pg.screenshot(path=f"{a.shots}/{name}.png")

    run("point", "spoon", expect="^points spoon")  # before depth: must move onto the surface once depth exists
    assert pg.evaluate(LABELS) == [""], "a distance label without any depth"
    # Record the largest progress bar value while depth runs; the bar must fill and hide at the end.
    pg.evaluate("window.maxBar = 0; window.barPoll = setInterval(() => { const b = document.getElementById('depthBar'); if (b.hasAttribute('value')) maxBar = Math.max(maxBar, b.value); }, 200)")
    pg.fill("#grid", "6.25"); run(None, done="Depth done", expect="36/36")
    assert pg.evaluate("clearInterval(barPoll), maxBar") >= 0.5, "the depth progress bar did not fill"
    assert pg.evaluate("document.getElementById('depthBar').hidden"), "the depth progress bar did not hide"
    assert pg.evaluate(ON_SURFACE) < 1e-6, "point not re-placed on the depth surface"
    # A depth answer without samples must keep the previous depth, not leave the mesh without samples.
    before = pg.evaluate("app.state.depth.length")
    pg.route("**/api/generate", lambda r: r.fulfill(json={"text": "", "multi_modal": [], "seconds": 0, "new_tokens": 0, "model": "8B"}))
    pg.click("#depth"); pg.wait_for_function(DONE, arg="Depth done")
    assert pg.evaluate("document.getElementById('status').dataset.error") == "1", "empty depth answer not reported"
    assert pg.evaluate("app.state.depth.length") == before, "empty depth answer replaced the depth samples"
    pg.unroute("**/api/generate")
    assert re.fullmatch(r"~\d+\.\d\d m", pg.evaluate(LABELS)[0]), "no estimated (~) distance label from the depth surface"
    pg.click("#orbitBtn")
    run("box3d", "cup", expect="^box cup")
    du, dv = pg.evaluate(BOX_REPROJ); assert abs(du) < .02 and abs(dv) < .02, f"box center reprojects off by {du:.3f}, {dv:.3f}"
    pg.click("#flatBtn")  # 2D view: the image with the box edges projected onto it
    assert pg.evaluate(FLAT_BOX), "2D view hidden, or no projected box edges"
    assert re.fullmatch(r"\d+\.\d\d m", pg.evaluate(LABELS)[0]), "no distance label at the box center"
    shot("flat-box3d"); pg.click("#flatBtn")
    run("depthObj", "spoon", expect=r"^points_3d .*at [\d.]+ m")
    assert re.fullmatch(r"\d+\.\d\d m", pg.evaluate(LABELS)[0]), "no distance label from the model's own depth"
    run("segment", "cup", expect="^mask: cup")
    assert pg.evaluate("app.state.masks.length") >= 1, "no mask image decoded (mask_png missing?)"
    click_at(.2, .85); click_at(.5, .5)
    run("normalPts"); assert pg.evaluate(COUNT, "ArrowHelper") == 2
    run("dopoints", "put the spoon in the cup", expect=r"^dopoints .*: \d+ point")  # decoded element, not raw tags
    pg.click("#povBtn"); shot("camera-view")

    # Multi-view: click the headlight in image 1 of the stereo pair; the model must find it in image 2.
    upload(os.path.join(IMAGES, "sk_motorcycle_left.png"), os.path.join(IMAGES, "sk_motorcycle_right.png"))
    click_at(.725, .31)
    run("multiview", expect=r"^points .*on image 2")
    assert pg.evaluate(VIEWS) == [0, 1], "no point overlay on both images"
    assert pg.evaluate("document.getElementById('flat').hidden"), "image 1 must stay in the 3D scene"
    pg.select_option("#viewSel", "1")  # image 2 has no 3D scene: the 2D view opens
    assert not pg.evaluate("document.getElementById('flat').hidden"), "image 2 did not open the 2D view"
    shot("multiview-image2")
    pg.click("#flatBtn")  # back to the 3D scene, which belongs to image 1
    assert pg.evaluate("[app.state.view, document.getElementById('flat').hidden]") == [0, True], "the 3D scene did not go back to image 1"

    # Video: the browser samples the 4 s clip at 2 frames per second; the track must cover several frames.
    upload(os.path.join(IMAGES, "coffee_pan.mp4"))
    assert pg.evaluate("[app.state.imgs.length, app.state.times.at(-1)]") == [8, 3.5], "clip not sampled as 8 frames, 0 to 3.5 s"
    run("track", "cup", expect=r"^video_(tracks|points) cup")
    views = pg.evaluate(VIEWS)
    assert len(views) >= 4, f"video result on too few frames: {views}"
    assert pg.evaluate("app.results.children.length") == 0, "a video result went into the 3D scene"
    pg.select_option("#viewSel", str(views[len(views) // 2])); shot("video-frame")
    pg.locator("#preview").click()  # a click on a video frame carries the time of that frame
    assert pg.evaluate("app.state.clicks[0].time === app.state.times[app.state.view] && app.state.view > 0"), "click without its frame time"
    run("videoCap", expect=r"\w+ \w+ \w+")  # a text answer about the clip
    b.close()

assert not errs, errs
print("OK, screenshots in", os.path.abspath(a.shots))
