#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["playwright"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Render test-images/synthetic_toast.png: a toaster, two slices of bread and a jar of jam on a counter (Three.js, headless Chrome).

    test-images/make_synthetic.py

Prints the ground truth: the camera FoV and the depth (along the camera axis) of each object center, in meters.
"""
import json, os, pathlib, tempfile
from playwright.sync_api import sync_playwright

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_toast.png")
W, H = 1200, 900

PAGE = """<!DOCTYPE html><html><body style="margin:0;background:#000">
<script type="importmap">{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
const W = %W%, H = %H%;
const r = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
r.setSize(W, H); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
r.toneMapping = THREE.ACESFilmicToneMapping; r.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(r.domElement);
const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(r).fromScene(new RoomEnvironment(), 0.04).texture;
scene.background = new THREE.Color(0xd9d4cc);

// Procedural textures: no image files.
function tex(w, h, draw) { const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; }
const rnd = (() => { let s = 7; return () => (s = (s * 16807) % 2147483647) / 2147483647; })();  // fixed seed: same picture each run
const wood = tex(1024, 1024, (g, w, h) => {
  g.fillStyle = '#a8794e'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 260; i++) { g.strokeStyle = `rgba(${90 + rnd() * 40},${55 + rnd() * 25},${30 + rnd() * 15},${0.15 + rnd() * 0.25})`;
    g.lineWidth = 1 + rnd() * 3; const y = rnd() * h; g.beginPath(); g.moveTo(0, y);
    for (let x = 0; x <= w; x += 64) g.lineTo(x, y + Math.sin(x / 90 + i) * 6 + rnd() * 3); g.stroke(); }
  for (let k = 1; k < 4; k++) { g.fillStyle = 'rgba(60,35,20,0.35)'; g.fillRect(0, k * h / 4 - 1, w, 2); } });
wood.wrapS = wood.wrapT = THREE.RepeatWrapping; wood.repeat.set(2, 2);
const crumb = tex(256, 256, (g, w, h) => {
  g.fillStyle = '#f0dcb0'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 900; i++) { g.fillStyle = `rgba(${170 + rnd() * 40},${130 + rnd() * 40},${80 + rnd() * 30},${0.25 + rnd() * 0.4})`;
    g.beginPath(); g.ellipse(rnd() * w, rnd() * h, 0.6 + rnd() * 2.2, 0.5 + rnd() * 1.6, rnd() * 3, 0, 7); g.fill(); } });
const label = tex(1024, 256, (g, w, h) => {
  g.fillStyle = '#fbf6ea'; g.fillRect(0, 0, w, h); g.fillStyle = '#b3122e'; g.fillRect(0, 0, w, 18); g.fillRect(0, h - 18, w, 18);
  g.font = 'bold 86px Georgia, serif'; g.textAlign = 'center'; g.fillStyle = '#7a0c1f';
  for (const x of [w / 4, 3 * w / 4]) { g.fillText('Strawberry', x, 120); g.font = 'italic 64px Georgia, serif'; g.fillText('Jam', x, 200); g.font = 'bold 86px Georgia, serif'; } });
const check = tex(256, 256, (g, w, h) => { const n = 8, s = w / n;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { g.fillStyle = (i + j) % 2 ? '#c8102e' : '#ffffff'; g.fillRect(i * s, j * s, s, s); } });

const shadow = (m) => { m.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } }); return m; };

// Counter and back wall
const counter = new THREE.Mesh(new THREE.PlaneGeometry(3, 2), new THREE.MeshStandardMaterial({ map: wood, roughness: 0.55 }));
counter.rotation.x = -Math.PI / 2; counter.receiveShadow = true; scene.add(counter);
const wall = new THREE.Mesh(new THREE.PlaneGeometry(3, 1.5), new THREE.MeshStandardMaterial({ color: 0xe8e2d6, roughness: 0.9 }));
wall.position.set(0, 0.75, -0.45); wall.receiveShadow = true; scene.add(wall);

// Toaster: 0.28 x 0.19 x 0.17 m, brushed steel, two slots, lever, black base
const toaster = new THREE.Group();
const steel = new THREE.MeshStandardMaterial({ color: 0xc9ccd1, metalness: 0.9, roughness: 0.28 });
const black = new THREE.MeshStandardMaterial({ color: 0x1b1b1d, roughness: 0.6 });
const body = new THREE.Mesh(new RoundedBoxGeometry(0.28, 0.19, 0.17, 6, 0.035), steel); body.position.y = 0.105; toaster.add(body);
const base = new THREE.Mesh(new RoundedBoxGeometry(0.29, 0.02, 0.18, 4, 0.008), black); base.position.y = 0.01; toaster.add(base);
for (const z of [-0.035, 0.035]) {
  const slot = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.004, 0.026), new THREE.MeshStandardMaterial({ color: 0x050505, roughness: 1 }));
  slot.position.set(0, 0.199, z); toaster.add(slot); }
const lever = new THREE.Mesh(new RoundedBoxGeometry(0.03, 0.018, 0.04, 3, 0.006), black); lever.position.set(0.155, 0.15, 0.02); toaster.add(lever);
const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.012, 24), black); knob.rotation.z = Math.PI / 2; knob.position.set(0.146, 0.07, 0.04); toaster.add(knob);
toaster.position.set(-0.12, 0, -0.1); toaster.rotation.y = 0.35; scene.add(shadow(toaster));

// Bread slice: a dome-topped profile, crumb face and crust sides
function slice() {
  const s = new THREE.Shape(), w = 0.055, h = 0.05;
  s.moveTo(-w, -h); s.lineTo(w, -h); s.lineTo(w, h * 0.55);
  s.bezierCurveTo(w * 1.25, h * 1.35, w * 0.35, h * 1.45, 0, h * 1.25);
  s.bezierCurveTo(-w * 0.35, h * 1.45, -w * 1.25, h * 1.35, -w, h * 0.55); s.lineTo(-w, -h);
  const g = new THREE.ExtrudeGeometry(s, { depth: 0.012, bevelEnabled: true, bevelThickness: 0.002, bevelSize: 0.003, bevelSegments: 3, curveSegments: 24 });
  g.center();
  const uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * 8 + 0.5, uv.getY(i) * 8 + 0.5);
  return new THREE.Mesh(g, [new THREE.MeshStandardMaterial({ map: crumb, roughness: 0.95 }),
                            new THREE.MeshStandardMaterial({ color: 0x9c5a24, roughness: 0.8 })]);
}
const s1 = slice(); s1.rotation.set(-Math.PI / 2, 0, 0.5); s1.position.set(0.05, 0.009, 0.17); scene.add(shadow(s1));
const s2 = slice(); s2.rotation.set(-Math.PI / 2 + 0.06, 0.05, -0.35); s2.position.set(0.13, 0.024, 0.2); scene.add(shadow(s2));

// Jam jar: glass, red jam, gingham lid, label
const jar = new THREE.Group();
const glass = new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 0, roughness: 0.05, transmission: 0.9, thickness: 0.004, ior: 1.5, transparent: true, opacity: 0.35 });
const jarBody = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.1, 48), glass); jarBody.position.y = 0.05; jar.add(jarBody);
const jam = new THREE.Mesh(new THREE.CylinderGeometry(0.039, 0.039, 0.085, 48), new THREE.MeshPhysicalMaterial({ color: 0x8a0a1e, roughness: 0.25, clearcoat: 0.6 }));
jam.position.y = 0.045; jar.add(jam);
const lab = new THREE.Mesh(new THREE.CylinderGeometry(0.0425, 0.0425, 0.045, 48, 1, true), new THREE.MeshStandardMaterial({ map: label, roughness: 0.7 }));
lab.position.y = 0.045; lab.rotation.y = -0.4 + Math.PI / 2; jar.add(lab);  // one "Strawberry" faces the camera
const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.046, 0.018, 48), new THREE.MeshStandardMaterial({ color: 0xffffff, map: check, roughness: 0.5 }));
lid.position.y = 0.109; jar.add(lid);
jar.position.set(0.26, 0, -0.04); scene.add(shadow(jar));

// Light and camera
scene.add(new THREE.HemisphereLight(0xfff6e8, 0x6b5440, 0.6));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.4); sun.position.set(-0.6, 1.2, 0.8); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.1, far: 3 });
sun.shadow.radius = 4; sun.shadow.bias = -0.0005; scene.add(sun);
const cam = new THREE.PerspectiveCamera(40, W / H, 0.01, 10);
cam.position.set(0.02, 0.33, 0.72); cam.lookAt(0.05, 0.07, 0); cam.updateMatrixWorld();
r.render(scene, cam);

// Ground truth: FoV, and the depth of each object center along the camera axis
const vfov = cam.fov, hfov = 2 * Math.atan(Math.tan(vfov * Math.PI / 360) * cam.aspect) * 180 / Math.PI;
const depth = (o) => { const b = new THREE.Box3().setFromObject(o), c = b.getCenter(new THREE.Vector3()), p = c.clone().applyMatrix4(cam.matrixWorldInverse);
  const n = c.clone().project(cam); return { depth_m: +(-p.z).toFixed(3), x_norm: +((n.x + 1) / 2).toFixed(3), y_norm: +((1 - n.y) / 2).toFixed(3) }; };
window.truth = { hfov: +hfov.toFixed(2), vfov, toaster: depth(toaster), bread_1: depth(s1), bread_2: depth(s2), jam_jar: depth(jar) };
window.done = true;
</script></body></html>"""

with tempfile.TemporaryDirectory() as d, sync_playwright() as p:
    page_file = pathlib.Path(d, "scene.html")
    page_file.write_text(PAGE.replace("%W%", str(W)).replace("%H%", str(H)))
    b = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": W, "height": H})
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(page_file.as_uri())
    pg.wait_for_function("window.done === true || false", timeout=60000)
    pg.locator("canvas").screenshot(path=OUT)
    truth = pg.evaluate("window.truth")
    b.close()
assert not errs, errs
print(OUT)
print(json.dumps(truth, indent=1))
