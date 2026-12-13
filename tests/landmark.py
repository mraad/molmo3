#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["playwright"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Test bundled Notre-Dame, or use --sceaux after downloading openMVG photos. Requires the local server."""
import argparse
import glob
import os

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000/")
ap.add_argument("--sceaux", action="store_true")
a = ap.parse_args()
photos = sorted(glob.glob("data/ImageDataset_SceauxCastle-*/images/100_710[2-8].JPG"))
assert not a.sceaux or len(photos) == 7, "download the seven castle views first (README.md)"
os.makedirs("results/shots", exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--ignore-gpu-blocklist"])
    pg = browser.new_page(viewport={"width": 1400, "height": 850})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: print(m.text) if m.type == "error" else None)
    pg.goto(a.url)
    pg.wait_for_function("!!window.app")
    if a.sceaux:
        pg.set_input_files("#file", photos)
    else:
        pg.click("#paris")
    pg.click("#reconstruct")
    pg.wait_for_function("app.state.showCloud || document.querySelector('#status').dataset.error === '1'", timeout=200000)
    print(pg.inner_text("#status"), pg.inner_text("#cloudInfo"), flush=True)
    assert pg.evaluate("app.state.showCloud")
    assert pg.evaluate("""n => {
        const s = app.state.sfm;
        return s.cameras.length === n && s.points.length > 500 && s.error < 1 &&
          Math.hypot(...s.cameras[0].center) < 1e-6 && Math.hypot(...s.cameras[n-1].center) > .1;
    }""", 7 if a.sceaux else 2)
    pg.wait_for_timeout(500)
    name = "sceaux" if a.sceaux else "notre-dame"
    pg.screenshot(path=f"results/shots/{name}.png")
    pg.click("#scaleCloud")
    pg.wait_for_function("!document.querySelector('#scaleCloud').disabled", timeout=600000)
    print(pg.inner_text("#status"), flush=True)
    print(pg.inner_text("#cloudInfo"))
    assert "baseline" in pg.inner_text("#cloudInfo")
    pg.wait_for_timeout(500)
    pg.screenshot(path=f"results/shots/{name}-metric.png")
    pg.select_option("#viewSel", "1")
    assert not pg.evaluate("app.state.showCloud")
    pg.click("#florence")
    pg.wait_for_function("app.state.imgs.length === 1")
    assert pg.is_hidden("#reconstruct") and not pg.evaluate("app.state.sfm")
    assert "Jebulon" in pg.inner_text("#credit")
    assert not errors, errors
    browser.close()
