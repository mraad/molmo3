# /// script
# dependencies = ["playwright"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Browser checks with deterministic server replies, including the optional MoGe path."""
import argparse
import base64
import struct

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000/")
a = ap.parse_args()

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--ignore-gpu-blocklist"])
    pg = browser.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(a.url)
    pg.wait_for_function("!!window.app")
    requests, pending = [], []
    dense = dict(w=2, h=2, hfov=56, depth=base64.b64encode(struct.pack("<4e", 1, 1, 1, 1)).decode())

    def sidecar(route):
        requests.append(route.request.url)
        route.fulfill(json=dense)

    def generate(route):
        if b"field of view" in route.request.post_data_buffer:
            route.fulfill(json=dict(seconds=0, text="", multi_modal=[
                dict(type="camera_intrinsics", coordinates=[dict(hfov=60, vfov=45)])]))
        else:
            pending.append(route)

    def start():
        pg.click("#depth")
        for _ in range(200):
            if pending:
                return
            pg.wait_for_timeout(30)
        raise AssertionError(pg.inner_text("#status"))

    def finish(values):
        coords = [dict(x_norm=.25 + .5 * (i % 2), y_norm=.25 + .5 * (i // 2), depth=d) for i, d in enumerate(values)]
        pending.pop().fulfill(json=dict(model="8B", seconds=1, text="", multi_modal=[dict(type="points_3d", coordinates=coords)]))
        pg.wait_for_function("!document.querySelector('#depth').disabled")

    pg.route("**/api/dense_depth", sidecar)
    pg.route("**/api/generate", generate)
    pg.set_input_files("#file", "test-images/sk_coffee.png")
    pg.fill("#grid", "2")
    start()
    pg.wait_for_selector("#previewNote")
    assert pg.evaluate("app.state.dense.preview")
    finish([1, 2, 4, 5])
    assert pg.evaluate("app.state.dense.s") == 3
    start()
    finish([-1] * 4)
    assert len(requests) == 1 and pg.evaluate("app.state.dense.s") == 3
    dense["relative"] = True
    pg.set_input_files("#file", "test-images/sk_motorcycle_left.png")
    start()
    finish([1, 2, 4, 5])
    assert len(requests) == 2 and pg.evaluate("app.state.dense") is None
    assert "relative depth" in pg.inner_text("#answer")
    assert not errors, errors
    browser.close()
print("Dense preview, median, cache, invalid depths and relative fallback passed")
