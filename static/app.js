import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

// Scene frame = model camera frame (x right, y down, z forward) flipped by D = diag(1,-1,-1),
// so the model camera sits at the origin looking down -Z, as a Three.js camera does.
const $ = (id) => document.getElementById(id);
const DEG = Math.PI / 180;

const PRESETS = {
  caption:    ['Caption', 'Describe this image.'],
  qa:         ['Question answering', '{q}'],
  point:      ['Point', 'Point to the {q}.'],
  count:      ['Count', 'How many {q} are there?'],
  segment:    ['Segment', 'Segment the {q}.'],
  depthObj:   ['Depth of object (3D points)', 'Point to the {q} and tell me how far each is from the camera.'],
  normalObj:  ['Surface normals of object', 'Point to the {q} and give the surface normal at each.'],
  box3d:      ['3D bounding boxes', 'Find the 3D boxes for {q}.'],
  fov:        ['Camera field of view', 'Give the horizontal and vertical field of view of this image, in degrees.'],
  depthPts:   ['Depth at clicked points', 'What is the depth of {points}?'],
  normalPts:  ['Normals at clicked points', 'What is the surface normal at each of these points? {points}'],
  afford:     ['Affordance (where to grasp)', 'Point to where I should grasp the {q}.'],
  trajectory: ['Trajectory (optionally click start and destination)', 'Predict five ordered 2D waypoints for this action: {q}. Both axes range from 0 to 1000. Output only a JSON array of [x,y] pairs.'],
  dopoints:   ['DoPoints (step-by-step with points)', 'Give step-by-step instructions, with points, to {q}.'],
  spatial:    ['Spatial QA', '{q}'],
  // {n} is the image count. The model answers one line per image: a point, or "not visible."
  multiview:  ['Multi-view point (2–7 images; click a point in image 1)', 'Track this point from Image 1 through all {n} images: {points}'],
  videoCap:   ['Video: describe', 'Describe this video.'],
  track:      ['Video: track', 'Track the {q}.'],
};
const MAX_IMAGES = 7;  // the server's limit
// Depth points per batched chunk: one request with 144 points returned no depths on a 10 MP photo; 36 per chunk worked.
const DEPTH_CHUNK = 36;

const state = {
  files: [], imgs: [],  // what the server gets (images, or the JPEG frames of a video) and the same as bitmaps to draw
  times: null,        // video only: the time of each frame, in seconds
  view: 0,            // index of the image or frame in the preview. Image 1 (index 0) owns the 3D scene and the depth
  hfov: 60, vfov: 45, fovKnown: false,  // degrees; reset per upload
  depth: [],          // valid metric depth samples at normalized image coordinates
  depthGrid: null,    // validity of each requested cell
  dense: null,        // {w, h, map, s}: MoGe-3 L depth (moge_server.py) x s, s fitted to the Molmo3 samples; null = IDW only
  clicks: [],         // [{x_norm, y_norm, mm_ix | time}] user input points
  doc: null,          // last answer; rebuildScene re-places it whenever depth or FoV changes
  masks: [],          // tinted mask canvases for doc (decoded once, async); each has .view
  overlays: [],       // 2D points/paths for the preview/texture, rebuilt with the 3D results; .view = its image (none = all)
};

// ---------- UI ----------
for (const [k, [label]] of Object.entries(PRESETS)) $('task').add(new Option(label, k));
const fillPrompt = () => {
  $('prompt').value = PRESETS[$('task').value][1].replaceAll('{q}', $('query').value.trim()).replaceAll('{n}', state.imgs.length || 1);
};
$('task').onchange = fillPrompt; $('query').oninput = fillPrompt; fillPrompt();
// An error meant for the user: busy() shows it in the status line and does not log it as a console error.
const fail = (msg) => Object.assign(new Error(msg), { user: true });
// The value of a number input, clamped to its own min/max (index.html holds the limits once).
const intInput = (id) => { const e = $(id); return Math.max(+e.min, Math.min(+e.max, Math.round(+e.value || +e.defaultValue))); };
const status = (s, err) => { const t = $('status'); t.textContent = s; t.style.color = err ? '#e77' : '#8c8'; t.dataset.error = err ? '1' : ''; };

// The frames to show the model, sampled as the model's own loader does: every 0.5 s, or evenly spaced when
// that is more than the frame limit. Frames are at most 640 px wide (the model resizes them to 378 px).
async function sampleVideo(file) {
  const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.src = URL.createObjectURL(file);
  const until = (ev) => new Promise((ok, bad) => { v.addEventListener(ev, ok, { once: true }); v.onerror = () => bad(fail('The browser cannot play this video.')); });
  try {
    await until('loadeddata');
    const max = intInput('frames');
    const n = Math.min(max, Math.ceil(v.duration * 2)), step = Math.max(0.5, v.duration / max);
    const cv = document.createElement('canvas'); cv.width = Math.min(640, v.videoWidth); cv.height = Math.round(cv.width * v.videoHeight / v.videoWidth);
    const files = [], imgs = [], times = [];
    for (let i = 0; i < n; i++) {
      const seeked = until('seeked'); v.currentTime = i * step; await seeked;
      cv.getContext('2d').drawImage(v, 0, 0, cv.width, cv.height);
      files.push(await new Promise((ok) => cv.toBlob(ok, 'image/jpeg', 0.9))); imgs.push(await createImageBitmap(cv)); times.push(i * step);
    }
    return { files, imgs, times };
  } finally { URL.revokeObjectURL(v.src); }
}

$('file').onchange = () => $('file').files.length && busy('Loading', () => loadFiles([...$('file').files]));
$('paris').onclick = () => example(['notre-dame-1.jpg', 'notre-dame-2.jpg'], 'fotokoci and Gary Todd');
$('florence').onclick = () => example(['duomo.jpg'], 'Jebulon');

function example(names, authors) {
  return busy('Loading example', async () => {
    const files = await Promise.all(names.map(async name => {
      const res = await fetch('examples/' + name);
      if (!res.ok) throw fail('Could not load ' + name);
      return new File([await res.blob()], name, { type: 'image/jpeg' });
    }));
    await loadFiles(files, authors);
    $('file').value = '';
  });
}

let originalPhoto;
$('trimControls').onsubmit = (event) => {
  event.preventDefault();
  const trim = +$('trim').value;
  if (originalPhoto && trim !== originalPhoto.trim)
    busy('Updating crop', () => loadFiles([originalPhoto.file], originalPhoto.authors, trim));
};

async function loadFiles(fs, authors, trim = 0) {
  const video = fs[0].type.startsWith('video/');
  if (!video && fs.length > MAX_IMAGES) throw fail(`Choose at most ${MAX_IMAGES} images.`);
  const file = fs[0];
  if (trim) {
    const im = await createImageBitmap(file);
    const cv = document.createElement('canvas');
    cv.width = im.width; cv.height = Math.max(1, Math.round(im.height * (100 - trim) / 100));
    cv.getContext('2d').drawImage(im, 0, 0);
    const blob = await new Promise(ok => cv.toBlob(ok, 'image/jpeg', 0.97));
    if (!blob) throw fail('Could not crop this image. Try a smaller photo.');
    fs = [new File([blob], 'trimmed.jpg', { type: blob.type })];
  }
  const { files, imgs, times = null } = video ? await sampleVideo(fs[0]) : { files: fs, imgs: await Promise.all(fs.map((f) => createImageBitmap(f))) };
  const W = imgs[0].width, H = imgs[0].height;
  originalPhoto = !video && files.length === 1 ? { file, authors, trim } : null;
  $('trimControls').hidden = !originalPhoto;
  $('trim').value = trim;
  $('credit').hidden = !authors;
  $('credit').textContent = authors ? `CC0 · ${authors} · Wikimedia Commons` : '';
  leaveCloud(); clearGroup(cloud);
  $('reconstruct').hidden = !!times || files.length < 2;
  $('reconstruct').textContent = 'Reconstruct views';
  $('cloudInfo').textContent = '';
  Object.assign(state, { sfm: null, files, imgs, times, depth: [], depthGrid: null, dense: null, denseCache: null, clicks: [], doc: null, masks: [], fovKnown: false, hfov: 60 });
  state.vfov = 2 * Math.atan(Math.tan(state.hfov / 2 * DEG) * H / W) / DEG;
  $('viewSel').replaceChildren(...imgs.map((_, i) => new Option(times ? `Frame ${i + 1} of ${imgs.length} (${times[i].toFixed(1)} s)` : `Image ${i + 1} of ${imgs.length}`, i)));
  $('viewSel').hidden = imgs.length < 2;
  $('raw').textContent = ''; fillPrompt();  // {n} follows the image count
  setView(0); rebuildScene(); setPOV();
  if (times) showFlat(true);  // a video has no 3D scene
  status(`${times ? `${imgs.length} video frames` : imgs.length > 1 ? `${imgs.length} images` : `${W}×${H}`} loaded. ` +
    (times ? 'Pick a frame to see its results.' : 'Run "Detect depth" to build the 3D surface.'));
}
$('viewSel').onchange = () => setView(+$('viewSel').value);
// Show image (or frame) i in the preview. Only image 1 has a 3D scene, so any other one opens the 2D view.
function setView(i) {
  const im = state.imgs[i];
  state.view = i; $('viewSel').value = i;
  const w = Math.min(2048, im.width), h = Math.round(w * im.height / im.width);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; texture.dispose(); }  // a GPU texture cannot change size in place
  if (i > 0 && flat.hidden) showFlat(true); else redraw();
}
// The image (or video frame) that a click or an answer coordinate is on: `mm_ix`, or for a video the frame nearest to `time`.
function viewOf(c) {
  if (!state.times) return c.mm_ix ?? 0;
  return state.times.reduce((best, t, i) => (Math.abs(t - c.time) < Math.abs(state.times[best] - c.time) ? i : best), 0);
}
$('preview').onclick = (e) => {
  if (!state.imgs.length) return;
  const r = e.target.getBoundingClientRect();
  state.clicks.push({ x_norm: (e.clientX - r.left) / r.width, y_norm: (e.clientY - r.top) / r.height,
    ...(state.times ? { time: state.times[state.view] } : { mm_ix: state.view }) });
  redraw();
};
$('clearPts').onclick = () => { state.clicks = []; redraw(); };
$('clearRes').onclick = () => { state.doc = null; state.masks = []; placeResults(); };
$('run').onclick = () => runTask();
$('depth').onclick = () => detectDepth();

// ---------- server ----------
// `firstOnly`: send image 1 alone (the first frame of a video, as an image). The 3D scene and the depth belong to it.
async function callModel(prompt, { points, maxTokens = 512, firstOnly, model = $('model').value, chunk, requestId } = {}) {
  if (!state.files.length) throw fail('Upload an image first.');
  const fd = new FormData();
  for (const f of firstOnly ? state.files.slice(0, 1) : state.files) fd.append('image', f);
  if (state.times && !firstOnly) fd.append('times', JSON.stringify(state.times));
  fd.append('model', model); fd.append('prompt', prompt); fd.append('max_new_tokens', maxTokens);
  if (points?.length) fd.append('points', JSON.stringify(points));
  if (requestId) fd.append('request_id', requestId);
  if (chunk) fd.append('chunk', chunk);
  if (state.fovKnown) { fd.append('hfov', state.hfov); fd.append('vfov', state.vfov); }
  const res = await fetch('/api/generate', { method: 'POST', body: fd });
  if (!res.ok) throw Object.assign(new Error(`${res.status}: ${await res.text()}`), { user: res.status < 500 });  // 4xx: the request, 5xx: the server
  const doc = await res.json();
  $('raw').textContent = JSON.stringify(doc, (k, v) => (k === 'mask_png' ? '[png]' : v), 1);
  return doc;
}

async function busy(label, fn, keepCloud = false) {
  if (!keepCloud) leaveCloud();
  const btns = [...document.querySelectorAll('#side button, #file, #trim')];
  btns.forEach((b) => (b.disabled = true)); status(label + '…');
  try { await fn(); } catch (e) { status(e.message, true); if (!e.user) console.error(e); }
  finally { btns.forEach((b) => (b.disabled = false)); }
}

// The processor turns the model's <camera hfov vfov> tag into a camera_intrinsics element.
function parseFov(doc) {
  const c = (doc.multi_modal || []).find((e) => e.type === 'camera_intrinsics')?.coordinates?.[0];
  return c && [c.hfov, c.vfov].every(x => Number.isFinite(x) && x > 0 && x < 180) ? [c.hfov, c.vfov] : null;
}
function setFov(f) {
  if (state.fovKnown || !f) return false;
  [state.hfov, state.vfov] = f; state.fovKnown = true; rebuildScene(); return true;
}

function runTask() {
  const task = $('task').value;
  const usesPoints = $('prompt').value.includes('{points}');
  if (usesPoints && !state.clicks.length) return status('Click the image to add points first.', true);
  if (task === 'multiview' && (state.times || state.imgs.length < 2)) return status(`Upload 2 to ${MAX_IMAGES} images first.`, true);
  return busy('Running ' + PRESETS[task][0], async () => {
    let prompt = $('prompt').value;
    // Keep one camera for the whole scene: give 3D boxes the known FoV (card: "..., vfov=45.00 and hfov=60.00.").
    if (task === 'box3d' && state.fovKnown && !/vfov=/.test(prompt))
      prompt = prompt.replace(/\.?\s*$/, `, vfov=${state.vfov.toFixed(2)} and hfov=${state.hfov.toFixed(2)}.`);
    let endpoints;
    if (task === 'trajectory') {
      if (state.imgs.length !== 1 || state.times) throw fail('Choose one image for a trajectory.');
      if (state.clicks.length) {
        if (state.clicks.length !== 2) throw fail('Click the start and destination, or clear the clicks.');
        endpoints = state.clicks.map(c => [c.x_norm, c.y_norm]);
        const [start, end] = endpoints.map(p => JSON.stringify(p.map(t => Math.round(t * 1000))));
        prompt += ` Fill in the three intermediate waypoints along the path in image coordinates (0-1000). Copy the first and last pairs exactly. Return this JSON array with the question marks replaced by numbers: [${start},[?,?],[?,?],[?,?],${end}]`;
      }
    }
    const doc = await callModel(prompt, { points: usesPoints ? state.clicks : null,
      maxTokens: { caption: 1024, dopoints: 1024, videoCap: 1024, track: 2048 }[task] ?? 512 });
    if (task === 'trajectory') {
      const path = trajectoryPoints(doc);
      const near = (c, xy) => Math.hypot(c.x_norm - xy[0], c.y_norm - xy[1]) <= 0.05;
      if (!path || (endpoints && (!near(path[0], endpoints[0]) || !near(path.at(-1), endpoints[1])))) {
        await showDoc({ ...doc, multi_modal: [] });
        throw fail('No moving trajectory matching the request. See Raw JSON.');
      }
      await showDoc({ ...doc, multi_modal: [{ type: 'points', ordered: true, coordinates: path }] });
    } else await showDoc(doc);
    status(`Done in ${doc.seconds}s (${doc.model}, ${doc.new_tokens} tokens). ${state.fovKnown ? `FoV ${state.hfov.toFixed(1)}°×${state.vfov.toFixed(1)}°` : 'FoV assumed (run Detect depth or the FoV task).'}`);
  });
}

function trajectoryPoints(doc) {
  let coords = doc.multi_modal?.find(e => e.type === 'points' && e.ordered)?.coordinates;
  if (!coords) {
    let pairs;
    try { pairs = JSON.parse(doc.text.trim().replace(/^```(?:json)?\s*|\s*```$/gi, '')); }
    catch { return null; }
    if (!Array.isArray(pairs) || !pairs.every(p => Array.isArray(p) && p.length === 2 &&
        p.every(v => Number.isFinite(v) && v >= 0 && v <= 1000))) return null;
    coords = pairs.map(([x, y]) => ({ x_norm: x / 1000, y_norm: y / 1000 }));
  }
  return coords.some(c => c.x_norm !== coords[0].x_norm || c.y_norm !== coords[0].y_norm) ? coords : null;
}

// Dense depth for image 1 from /api/dense_depth: {w, h, map: Float32Array} or {error}. Optional: IDW is the fallback.
async function fetchDense() {
  try {
    const fd = new FormData(); fd.append('image', state.files[0]);
    const res = await fetch('/api/dense_depth', { method: 'POST', body: fd });
    if (!res.ok) return { error: `${res.status}: ${(await res.text()).slice(0, 200)}` };
    const j = await res.json();
    if (j.relative) return { error: "relative depth needs affine calibration" };
    if (j.error) return { error: j.error };  // moge_server.py not running
    const bin = atob(j.depth), half = new Uint16Array(bin.length >> 1);
    for (let i = 0; i < half.length; i++) half[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);  // little-endian float16
    const map = Float32Array.from(half, (x) => { const e = (x >> 10) & 31, m = x & 1023;  // depth is >= 0: no sign
      return e === 31 ? 0 : e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024); });
    if (!(j.w >= 2 && j.h >= 2 && map.length === j.w * j.h && map.some(d => d > 0))) return { error: "invalid dense map" };
    return { w: j.w, h: j.h, map, hfov: j.hfov };
  } catch (e) { return { error: e.message }; }
}

function median(values) {
  values.sort((a, b) => a - b);
  const k = values.length >> 1;
  return values.length % 2 ? values[k] : (values[k - 1] + values[k]) / 2;
}

function detectDepth() {
  const n = intInput('grid');
  const model = $('model').value;  // both requests go to one model, even if the list changes meanwhile
  const bar = $('depthBar');
  let active = true;
  return busy(`Detecting depth (${state.fovKnown ? '' : 'FoV, then '}${n}×${n} points)`, async () => {
    bar.removeAttribute('value'); bar.hidden = false;  // no value: the bar moves without a fraction until the grid starts
    if (!state.files.length) throw fail('Upload an image first.');
    const denseReq = (state.denseCache ? Promise.resolve(state.denseCache) : fetchDense()).then(dd => {
      if (!active || !dd.map) return dd;
      state.denseCache = dd;
      if (!state.depth.length) {
        state.dense = { ...dd, s: 1, preview: true };
        state.depthGrid = { n: 1, cells: [1] };
        rebuildScene(); setPOV();
        $('previewNote').hidden = false;
      }
      return dd;
    });
    // FoV is per image (reset on upload), so ask for it only once.
    let fovDoc = { seconds: 0, text: 'known' };
    if (!state.fovKnown) {
      fovDoc = await callModel(PRESETS.fov[1], { maxTokens: 64, firstOnly: true, model });
      if (!setFov(parseFov(fovDoc))) status('FoV not parsed; keeping assumed 60°.', true);
    }
    const grid = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) grid.push({ x_norm: (i + 0.5) / n, y_norm: (j + 0.5) / n });
    const per = Math.ceil(grid.length / Math.ceil(grid.length / DEPTH_CHUNK));  // points in the largest chunk (the server splits equally)
    const maxTokens = 64 + per * 24;
    const requestId = crypto.getRandomValues(new Uint32Array(4)).join('-');
    bar.dataset.request = requestId;
    const poll = setInterval(() => showProgress(bar, maxTokens, per, n * n, requestId), 500);
    const doc = await callModel(PRESETS.depthPts[1], { points: grid, maxTokens, firstOnly: true, model, requestId, chunk: DEPTH_CHUNK })
      .finally(() => { clearInterval(poll); delete bar.dataset.request; });
    const dd = await denseReq;
    // Points come back sorted by position, not input order, so use the returned coordinates as-is.
    const samples = (doc.multi_modal || []).filter(e => e.type === 'points_3d').flatMap(e => e.coordinates);
    const cells = new Uint8Array(n * n);
    const depth = [];
    for (const c of samples) {
      if (!(Number.isFinite(c.depth) && c.depth > 0 && [c.x_norm, c.y_norm].every(t => Number.isFinite(t) && t >= 0 && t <= 1))) continue;
      cells[depthCell(c.x_norm, c.y_norm, n)] = 1;
      depth.push({ u: c.x_norm, v: c.y_norm, d: c.depth });
    }
    if (!depth.length) throw fail("No valid depth samples. The previous depth is kept.");
    // One scale for the dense map: median of Molmo3 depth / dense depth at the samples (DIODE: docs/LITERATURE.md).
    const ratios = dd.map ? depth.map((s) => s.d / denseRaw(dd, s.u, s.v)).filter((r) => Number.isFinite(r) && r > 0) : [];
    const dense = ratios.length ? { ...dd, s: median(ratios) } : null;
    Object.assign(state, { depth, depthGrid: { n, cells }, dense });
    rebuildScene(); setPOV();
    const ds = state.depth.map((s) => s.d);
    $('answer').textContent = `${state.fovKnown ? '' : 'Assumed '}FoV ${state.hfov.toFixed(1)}° × ${state.vfov.toFixed(1)}° (${fovDoc.text})\n` +
      `${state.depth.length}/${n * n} depth samples, ${ds.length ? Math.min(...ds).toFixed(2) + "–" + Math.max(...ds).toFixed(2) + " m" : "no valid depth"}\n` +
      (dense ? `Surface: MoGe-3 L dense depth × ${dense.s.toFixed(2)} (scaled to the samples)` : `Surface: IDW between the samples (dense depth: ${dd.error || 'no overlap with the samples'})`);
    status(`Depth done in ${(fovDoc.seconds + doc.seconds).toFixed(1)}s (${doc.model}).`);
  }).finally(() => {
    active = false; bar.hidden = true;
    $('previewNote').hidden = true;
    if (state.dense?.preview) {
      state.dense = state.depthGrid = null;
      rebuildScene();
    }
  });
}

// Depth grid progress from the server's step count: each depth point takes 12 tokens (64 points: 768 tokens, 8B and 4B).
// The chunks run as one batch, so the steps of one chunk (`per` points) give the fraction of the whole grid.
async function showProgress(bar, maxTokens, per, points, requestId) {
  const p = await fetch('/api/progress?request_id=' + requestId).then((r) => r.json()).catch(() => null);
  if (bar.dataset.request !== requestId || p?.max_new_tokens !== maxTokens) return;  // another request, or the grid has not started yet
  const f = Math.min(1, p.tokens / 12 / per), done = Math.floor(f * points);
  bar.value = f;
  if (!bar.hidden) status(`Detecting depth: ${done} of ${points} points…`);
}

// ---------- geometry helpers ----------
function unproject(u, v, d, out = new THREE.Vector3()) {
  const tx = Math.tan(state.hfov / 2 * DEG), ty = Math.tan(state.vfov / 2 * DEG);
  return out.set((u - 0.5) * 2 * tx * d, -(v - 0.5) * 2 * ty * d, -d);
}
// Inverse of unproject: scene point (in front of the camera) to normalized image [u, v].
function project(p) {
  const tx = Math.tan(state.hfov / 2 * DEG), ty = Math.tan(state.vfov / 2 * DEG);
  return [0.5 + p.x / -p.z / (2 * tx), 0.5 - p.y / -p.z / (2 * ty)];
}
// Inverse-distance-weighted depth from the sparse samples; null when there are none.
function depthAt(u, v) {
  if (!state.depth.length || !hasDepthCell(u, v)) return null;
  return interpolateDepth(u, v);
}
function depthCell(u, v, n) {
  const cell = t => Math.max(0, Math.min(n - 1, Math.floor(t * n)));
  return cell(v) * n + cell(u);
}
// Bilinear sample of a dense map at normalized (u, v), pixel centres; 0 unless all four corners have depth.
function denseRaw({ w, h, map }, u, v) {
  const x = Math.min(Math.max(u * w - 0.5, 0), w - 1), y = Math.min(Math.max(v * h - 0.5, 0), h - 1);
  const x0 = Math.min(Math.floor(x), w - 2), y0 = Math.min(Math.floor(y), h - 2), fx = x - x0, fy = y - y0;
  const a = map[y0 * w + x0], b = map[y0 * w + x0 + 1], c = map[(y0 + 1) * w + x0], d = map[(y0 + 1) * w + x0 + 1];
  if (!(a > 0 && b > 0 && c > 0 && d > 0)) return 0;
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}
// A grid cell where Molmo3 gave no depth stays a hole; with dense depth, MoGe's mask also counts (as scored in tests/depth_eval.py).
function hasDepthCell(u, v) {
  const { cells, n } = state.depthGrid;
  return cells[depthCell(u, v, n)] === 1 && (!state.dense || denseRaw(state.dense, u, v) > 0);
}
// Scaled dense depth at (u, v). At a mask edge (a mesh vertex or a splat neighbour just outside MoGe's mask), the
// nearest valid map pixel within 3 px: mixing in IDW there would give spikes. 0 = no dense depth near (u, v).
function denseAt(u, v) {
  const D = state.dense, b = denseRaw(D, u, v);
  if (b > 0) return b * D.s;
  const x = u * D.w - 0.5, y = v * D.h - 0.5, x0 = Math.round(x), y0 = Math.round(y);
  let best = 0, bq = Infinity;
  for (let j = Math.max(0, y0 - 3); j <= Math.min(D.h - 1, y0 + 3); j++)
    for (let i = Math.max(0, x0 - 3); i <= Math.min(D.w - 1, x0 + 3); i++) {
      const d = D.map[j * D.w + i], q = (i - x) ** 2 + (j - y) ** 2;
      if (d > 0 && q < bq) { bq = q; best = d; }
    }
  return best * D.s;
}
function interpolateDepth(u, v) {
  const dd = state.dense && denseAt(u, v);
  if (dd > 0) return dd;  // deeper inside the mask only hidden geometry remains, so IDW there shows nowhere
  if (!state.depth.length) return 0;
  let wsum = 0, dsum = 0;
  for (const s of state.depth) {
    const q = (s.u - u) ** 2 + (s.v - v) ** 2;
    if (q < 1e-9) return s.d;
    const w = 1 / (q * q); wsum += w; dsum += w * s.d;
  }
  return dsum / wsum;
}
const sceneDepth = () => (state.depth.length ? Math.max(...state.depth.map((s) => s.d)) : 3);
const medianDepth = () => { const d = state.depth.map((s) => s.d).sort((a, b) => a - b); return d.length ? d[d.length >> 1] : 1.5; };

// ---------- 2D preview canvas, also the texture for the 3D image plane and surface ----------
const canvas = $('preview');
const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
const COLORS = ['#ff4d6d', '#4dd2ff', '#ffd24d', '#7dff4d', '#c04dff', '#ff8c4d'];
const BOX = '#ff8c4d', PATH = '#ff4dff', RAY = '#ffd24d', NORMAL = '#4dd2ff';

// Draws the image (or frame) state.view with only the marks that are on it.
function redraw() {
  const im = state.imgs[state.view]; if (!im) return;
  const g = canvas.getContext('2d'), w = canvas.width, h = canvas.height, s = w / 360;  // s: sidebar display scale
  const here = (o) => o.view == null || o.view === state.view;
  g.drawImage(im, 0, 0, w, h);
  g.globalAlpha = 0.45; for (const m of state.masks.filter(here)) g.drawImage(m, 0, 0, w, h); g.globalAlpha = 1;
  for (const o of state.overlays.filter(here)) {
    if (o.kind === 'pt') { g.fillStyle = o.color; g.strokeStyle = '#000'; g.lineWidth = s; g.beginPath(); g.arc(o.u * w, o.v * h, 4 * s, 0, 7); g.fill(); g.stroke(); }
    if (o.kind === 'segs') { g.strokeStyle = o.color; g.lineWidth = 1.5 * s; g.beginPath(); for (let i = 0; i < o.pts.length; i += 2) { g.moveTo(o.pts[i][0] * w, o.pts[i][1] * h); g.lineTo(o.pts[i + 1][0] * w, o.pts[i + 1][1] * h); } g.stroke(); }
    if (o.kind === 'path') { g.strokeStyle = o.color; g.lineWidth = 2 * s; g.beginPath(); o.pts.forEach(([u, v], i) => g[i ? 'lineTo' : 'moveTo'](u * w, v * h)); g.stroke(); }
  }
  // Distance labels, on top of the paths: white with a dark outline so that they read on any photo; left of the dot near the right edge.
  g.font = `bold ${10 * s}px system-ui, sans-serif`; g.lineJoin = 'round'; g.lineWidth = 3 * s; g.strokeStyle = '#000'; g.fillStyle = '#fff';
  for (const o of state.overlays.filter((o) => here(o) && o.label)) {
    const left = o.u > 0.85, x = o.u * w + (left ? -7 : 7) * s, y = o.v * h - 6 * s;
    g.textAlign = left ? 'right' : 'left'; g.strokeText(o.label, x, y); g.fillText(o.label, x, y);
  }
  g.strokeStyle = '#fff'; g.lineWidth = 2 * s;
  for (const c of state.clicks.filter((c) => viewOf(c) === state.view)) { g.beginPath(); g.moveTo(c.x_norm * w - 6 * s, c.y_norm * h); g.lineTo(c.x_norm * w + 6 * s, c.y_norm * h); g.moveTo(c.x_norm * w, c.y_norm * h - 6 * s); g.lineTo(c.x_norm * w, c.y_norm * h + 6 * s); g.stroke(); }
  if (flat.hidden) { texture.needsUpdate = true; requestRender(); return; }
  if (flat.width !== w || flat.height !== h) { flat.width = w; flat.height = h; }
  flat.getContext('2d').drawImage(canvas, 0, 0);
}

// Tinted mask canvas from the server's grayscale PNG, at the preview size (redraw never draws it larger).
async function maskCanvas(src, color) {
  const im = new Image(); im.src = src; await im.decode();
  const cv = document.createElement('canvas'); cv.width = canvas.width; cv.height = canvas.height;
  const g = cv.getContext('2d'); g.drawImage(im, 0, 0, cv.width, cv.height);
  const d = g.getImageData(0, 0, cv.width, cv.height), [r, gg, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
  for (let i = 0; i < d.data.length; i += 4) { const on = d.data[i] > 127; d.data[i] = r; d.data[i + 1] = gg; d.data[i + 2] = b; d.data[i + 3] = on ? 255 : 0; }
  g.putImageData(d, 0, 0); return cv;
}

// ---------- Three.js scene ----------
const renderer = new THREE.WebGLRenderer({ canvas: $('three'), antialias: true });
renderer.setPixelRatio(devicePixelRatio);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x111111);
const view = new THREE.PerspectiveCamera(55, 1, 0.01, 200);
const controls = new OrbitControls(view, renderer.domElement);
const grid = new THREE.GridHelper(20, 40, 0x333333, 0x222222); scene.add(grid);
const cameraRig = new THREE.Group(), surface = new THREE.Group(), results = new THREE.Group();
scene.add(cameraRig, surface, results);
let wire = false;
// Splats: one flat Gaussian per sample of image 1, at its interpolated depth (SHARP's initializer idea, without the model).
const SPLAT_RES = 384, SPLAT_SIGMA = 0.6;  // samples along the longer image side; sigma as a fraction of the sample spacing
// Depth-break cut: at an object edge the surface runs nearly along the view ray (an IDW ramp, or a real jump in dense depth).
// A splat stretched more than this (1 / |normal . ray|) is dropped, leaving a gap instead of a rubber sheet.
const SPLAT_MAX_STRETCH = 5;
let splatsOn = false, splatMesh = null;
scene.add(new SparkRenderer({ renderer, onDirty: () => requestRender() }));  // Spark sorts in a worker and asks for the next frame

function clearGroup(g) { for (const c of [...g.children]) { g.remove(c); c.traverse((o) => { if (o.isInstancedMesh) o.dispose(); o.geometry?.dispose(); o.material?.dispose(); }); } }
const line = (pts, color, opacity = 1) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, transparent: true, opacity }));

function rebuildScene() {
  clearGroup(cameraRig); clearGroup(surface);
  if (splatMesh) { scene.remove(splatMesh); splatMesh.dispose(); splatMesh = null; state.splats = null; }
  if (!state.imgs.length) return;
  const far = sceneDepth() * 1.1, planeD = Math.min(0.5, medianDepth() * 0.4);
  const o = new THREE.Vector3(), corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
  // Camera body + frustum edges to the far plane + the image plane inside the frustum.
  const body = new THREE.Mesh(new THREE.ConeGeometry(planeD * 0.15, planeD * 0.3, 4, 1, true), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
  body.rotation.x = Math.PI / 2; body.rotation.y = Math.PI / 4; body.position.z = planeD * 0.15; cameraRig.add(body);
  const farC = corners.map(([u, v]) => unproject(u, v, far));
  for (const c of farC) cameraRig.add(line([o, c], 0xffffff, 0.5));
  cameraRig.add(line([...farC, farC[0]], 0xffffff, 0.5));
  const nearC = corners.map(([u, v]) => unproject(u, v, planeD));
  cameraRig.add(line([...nearC, nearC[0]], 0xffffff));
  const pw = nearC[1].x - nearC[0].x, ph = nearC[0].y - nearC[3].y;
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(pw, ph), new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }));
  plane.position.set(0, 0, -planeD); cameraRig.add(plane);
  cameraRig.add(new THREE.AxesHelper(planeD * 0.4));

  // Depth surface: each vertex of a grid unprojected at its interpolated metric depth.
  if (state.depth.length || state.dense?.preview) {
    const { n } = state.depthGrid;
    const cols = n * Math.ceil(96 / n), rows = n * Math.max(1, Math.round(96 * state.imgs[0].height / state.imgs[0].width / n));
    const geo = new THREE.PlaneGeometry(1, 1, cols, rows);
    const indices = geo.index.array, visible = [];
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      if (!hasDepthCell((i + 0.5) / cols, (j + 0.5) / rows)) continue;
      const offset = 6 * (j * cols + i);
      visible.push(...indices.subarray(offset, offset + 6));
    }
    geo.setIndex(visible);
    const pos = geo.attributes.position, uv = geo.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      const u = uv.getX(i), v = 1 - uv.getY(i);
      const p = unproject(u, v, interpolateDepth(u, v)); pos.setXYZ(i, p.x, p.y, p.z);
    }
    surface.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, wireframe: wire })));
    if (state.depth.length) {
      const markers = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8),
        new THREE.MeshBasicMaterial({ color: 0x88ff88 }), state.depth.length);
      const matrix = new THREE.Matrix4();
      state.depth.forEach(({ u, v, d }, i) => {
        const r = .006 * d;
        markers.setMatrixAt(i, matrix.makeScale(r, r, r).setPosition(unproject(u, v, d)));
      });
      surface.add(markers);
    }
  }
  if (splatsOn && state.depth.length && !state.times) buildSplats();
  grid.position.y = unproject(0.5, 1, sceneDepth()).y - 0.01;  // the bottom image edge at the far depth
  placeResults();
}

function buildSplats() {
  const t0 = performance.now(), im = state.imgs[0];
  const w = im.width >= im.height ? SPLAT_RES : Math.round(SPLAT_RES * im.width / im.height);
  const h = im.width >= im.height ? Math.round(SPLAT_RES * im.height / im.width) : SPLAT_RES;
  const cv = new OffscreenCanvas(w, h), g = cv.getContext('2d'); g.drawImage(im, 0, 0, w, h);
  const rgba = g.getImageData(0, 0, w, h).data;
  // Depth at every sample; splats only where the surface has depth (hasDepthCell).
  const depth = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) depth[j * w + i] = interpolateDepth((i + 0.5) / w, (j + 0.5) / h);
  const tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3();
  const at = (i, j, out = tmp) => { i = Math.max(0, Math.min(w - 1, i)); j = Math.max(0, Math.min(h - 1, j)); return unproject((i + 0.5) / w, (j + 0.5) / h, depth[j * w + i], out); };
  const keep = [];
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (hasDepthCell((i + 0.5) / w, (j + 0.5) / h)) keep.push(j * w + i);
  const tx = new THREE.Vector3(), ty = new THREE.Vector3(), n = new THREE.Vector3(), e2 = new THREE.Vector3();
  const scales = new THREE.Vector3(), basis = new THREE.Matrix4(), q = new THREE.Quaternion(), color = new THREE.Color();
  let cut = 0;
  const mesh = splatMesh = new SplatMesh({
    maxSplats: keep.length,
    constructSplats: (splats) => {
      for (const k of keep) {
        const i = k % w, j = (k - i) / w;
        // Central differences span two samples, so half of them is one sample spacing on the surface.
        tx.subVectors(at(i + 1, j), at(i - 1, j, tmp2)).multiplyScalar(i > 0 && i < w - 1 ? 0.5 : 1);
        ty.subVectors(at(i, j + 1), at(i, j - 1, tmp2)).multiplyScalar(j > 0 && j < h - 1 ? 0.5 : 1);
        const sx = tx.length() * SPLAT_SIGMA, sy = ty.length() * SPLAT_SIGMA;
        n.crossVectors(tx, ty).normalize();
        const c = at(i, j);
        if (Math.abs(n.dot(c)) < c.length() / SPLAT_MAX_STRETCH) { cut++; continue; }
        tx.normalize(); e2.crossVectors(n, tx);
        q.setFromRotationMatrix(basis.makeBasis(tx, e2, n));
        scales.set(sx, sy, Math.min(sx, sy) * 0.1);
        color.setRGB(rgba[k * 4] / 255, rgba[k * 4 + 1] / 255, rgba[k * 4 + 2] / 255);
        splats.pushSplat(c, scales, q, 1, color);
      }
    },
  });
  scene.add(mesh);
  mesh.initialized.then(() => {
    if (mesh !== splatMesh) return;  // a newer rebuild replaced it
    state.splats = { count: keep.length - cut, cut, samples: keep.length, w, h, ms: Math.round(performance.now() - t0) };
    status(`${state.splats.count} splats from ${w}×${h} samples, ${cut} cut at depth breaks (built in ${state.splats.ms} ms).`);
    requestRender();
  });
}

// Place a grounded pixel in 3D: its own depth when the model gave one, else the depth surface, else the far plane.
function place(u, v, d) {
  const z = d > 0 ? d : depthAt(u, v) ?? sceneDepth();
  return unproject(u, v, z);
}
function addPoint(p, color) {
  const r = 0.012 * -p.z + 0.004;
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), new THREE.MeshBasicMaterial({ color }));
  m.position.copy(p); results.add(m);
  results.add(line([new THREE.Vector3(), p], RAY, 0.8));
}

const colorOf = (i) => COLORS[i % COLORS.length];

// Show a new answer: decode its masks once, adopt its camera if none is known, then place it.
async function showDoc(doc) {
  const masks = await Promise.all((doc.multi_modal || []).flatMap((el, i) => (el.mask_png || []).map((src, k) =>
    maskCanvas(src, colorOf(i)).then((cv) => Object.assign(cv, { view: el.mm_ids?.[k] ?? 0 })))));  // mm_ids: the image of each mask (absent with one image)
  Object.assign(state, { doc, masks });
  if (!setFov(parseFov(doc))) placeResults();  // setFov rebuilds the scene, which places the results
}

// Only image 1 of an image upload has a 3D scene (camera, depth); other images and all video frames are 2D only.
const in3d = (view) => view === 0 && !state.times;
// Distance label of a point on the image: the model's own depth, else (image 1 only) the depth surface as an
// estimate ("~"), else none. Depth is along the camera axis, as the model gives it, not the straight-line distance.
function distLabel(d, u, v, view) {
  if (d > 0) return `${d.toFixed(2)} m`;
  if (d != null) return undefined;
  const est = in3d(view) ? depthAt(u, v) : null;
  return est == null ? undefined : `~${est.toFixed(2)} m`;
}
// A 2D path through coordinates. On images it links the points of each image. A video path runs over time, so it shows on every frame.
function addPath(coords, color) {
  for (const [view, cs] of Map.groupBy(coords, (c) => (state.times ? null : viewOf(c))))
    if (cs.length > 1) state.overlays.push({ kind: 'path', color, view, pts: cs.map((c) => [c.x_norm, c.y_norm]) });
}

function canPlace(c) {
  return c.depth != null ? c.depth > 0 : !state.depthGrid || hasDepthCell(c.x_norm, c.y_norm);
}
function addOrdered(coords) {
  const firstView = coords.filter(c => in3d(viewOf(c)));
  if (firstView.length > 1 && firstView.every(canPlace))
    results.add(line(firstView.map(c => place(c.x_norm, c.y_norm, c.depth)), PATH));
  addPath(coords, PATH);
}

const markdown = window.markdownit({ html: false, breaks: true }).disable('image');
markdown.inline.ruler.before('html_inline', 'grounded_points', (parser, silent) => {
  if (parser.src[parser.pos] !== '<') return false;
  const match = /^<(dopoints|points) id="(\d+)">([^<]*)<\/\1>/.exec(parser.src.slice(parser.pos, parser.posMax));
  if (!match) return false;
  if (!silent) {
    const anchor = parser.env.anchors.get(Number(match[2]));
    if (anchor) {
      const span = parser.push('grounding_open', 'span', 1);
      span.attrSet('class', 'grounding');
      span.attrSet('style', `--dot: ${anchor.color}`);
      span.attrSet('title', anchor.label);
    }
    parser.push('text', '', 0).content = match[3] || anchor?.label || '';
    if (anchor) parser.push('grounding_close', 'span', -1);
  }
  parser.pos += match[0].length;
  return true;
});

// Build the 3D results, 2D overlays and answer text for state.doc from the current depth and FoV. Sync, so safe in rebuildScene.
// Every result gets a 2D overlay on its own image or frame. Only results on image 1 go into the 3D scene; a video has none.
function placeResults() {
  clearGroup(results); state.overlays = [];
  const doc = state.doc;
  if (!doc) { $('answer').textContent = ''; return redraw(); }
  const cam = parseFov(doc), lines = [], anchors = new Map();
  const where = (views) => (state.imgs.length > 1 ? ` on ${state.times ? 'frame' : 'image'} ${[...views].map((v) => v + 1).join(', ')}` : '');
  if (cam) lines.push(`camera: hfov ${cam[0].toFixed(1)}°, vfov ${cam[1].toFixed(1)}°`);
  let step = 0;
  for (const [i, el] of (doc.multi_modal || []).entries()) {
    const color = colorOf(i);
    if (el.type === 'camera_intrinsics') continue;
    if (el.type === 'segmentation') { lines.push(`mask: ${el.label ?? ''} (${(el.masks || []).length})`); continue; }
    if (el.type === 'bounding_boxes_3d') {
      for (const b of el.coordinates) {
        const [w, h, l] = b.size, [u, v] = b.center_2d_norm, bv = viewOf(b), size = b.size.map((x) => x.toFixed(2)).join('×');
        if (!in3d(bv)) {  // no camera for this image: the center only
          state.overlays.push({ kind: 'pt', u, v, color: BOX, view: bv, label: distLabel(b.depth, u, v, bv) });
          lines.push(`box ${el.label ?? ''}${where([bv])}: size ${size} m`);
          continue;
        }
        const center = b.center ? new THREE.Vector3(b.center[0], -b.center[1], -b.center[2]) : place(u, v, b.depth);
        // shortcut: assumes size[i] runs along rotation column i (Omni3D convention); check against a known box if boxes look swapped.
        const R = b.rotation, m = new THREE.Matrix4();  // rotation D·R·D with D = diag(1, -1, -1): this sign pattern
        m.set( R[0][0], -R[0][1], -R[0][2], center.x,
              -R[1][0],  R[1][1],  R[1][2], center.y,
              -R[2][0],  R[2][1],  R[2][2], center.z, 0, 0, 0, 1);
        const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, l)), new THREE.LineBasicMaterial({ color: BOX }));
        box.applyMatrix4(m); results.add(box);
        // Box edges on the 2D image, when the whole box is in front of the camera.
        const P = box.geometry.attributes.position, corners = [];
        for (let k = 0; k < P.count; k++) corners.push(new THREE.Vector3().fromBufferAttribute(P, k).applyMatrix4(box.matrix));
        if (corners.every((q) => q.z < 0)) state.overlays.push({ kind: 'segs', color: BOX, view: 0, pts: corners.map(project) });
        addPoint(center, BOX);
        state.overlays.push({ kind: 'pt', u, v, color: BOX, view: 0, label: `${(-center.z).toFixed(2)} m` });
        lines.push(`box ${el.label ?? ''}: center ${center.toArray().map((x) => x.toFixed(2)).join(', ')} m, size ${size} m`);
      }
      continue;
    }
    if (!el.coordinates?.length) continue;
    const track = el.type === 'video_tracks', views = new Set();
    for (const c of el.coordinates) {
      if (c.x_norm == null) continue;
      const cv = viewOf(c); views.add(cv);
      state.overlays.push({ kind: 'pt', u: c.x_norm, v: c.y_norm, color: track ? colorOf(c.object_id) : color, view: cv, label: distLabel(c.depth, c.x_norm, c.y_norm, cv) });
      if (el.type === 'dopoints') {
        const anchor = state.overlays.at(-1);
        anchor.label = ['Step ' + (++step), anchor.label].filter(Boolean).join(' · ');
        anchors.set(el.grounding_id, anchor);
      } else if (el.type === 'points') {
        anchors.set(el.grounding_id, { color, label: el.label || 'Point' });
      }
      if (!in3d(cv) || !canPlace(c)) continue;
      const p = place(c.x_norm, c.y_norm, c.depth);
      addPoint(p, color);
      if (el.type === 'dopoints') {
        const [, flag, ...vector] = el.motion_codes || [];
        const [x, y, z] = vector.map(Number);
        const length = Math.hypot(x, y, z);
        if (flag === '1' && vector.length === 3 && Number.isFinite(length) && length > 0)
          results.add(new THREE.ArrowHelper(new THREE.Vector3(x, -y, -z).normalize(), p, 0.3 * -p.z, PATH));
      }
      if (el.type === 'points_normal' && c.nx != null) {
        results.add(new THREE.ArrowHelper(new THREE.Vector3(c.nx, -c.ny, -c.nz).normalize(), p, 0.3 * -p.z, NORMAL, 0.08 * -p.z, 0.05 * -p.z));
      }
    }
    if (el.ordered) addOrdered(el.coordinates);
    // A video track: one path per object, through its points in time order.
    if (track) for (const [id, cs] of Map.groupBy(el.coordinates, (c) => c.object_id)) addPath(cs.toSorted((a, b) => a.time - b.time), colorOf(id));
    const depths = el.coordinates.filter((c) => c.depth > 0).map((c) => c.depth.toFixed(2) + ' m');
    lines.push(`${el.type} ${el.label ?? ''}: ${el.coordinates.length} point(s)${depths.length ? ' at ' + depths.join(', ') : ''}${where(views)}`);
  }
  const body = document.createElement('div');
  body.className = 'markdown';
  body.innerHTML = markdown.render(doc.text || '', { anchors });
  $('answer').replaceChildren(body, document.createTextNode(lines.join('\n')));
  redraw();
}

// COLMAP points and camera rays are in the first camera's x-right, y-down, z-forward frame.
const cloud = new THREE.Scene();
cloud.background = scene.background;
function leaveCloud() {
  if (!state.showCloud) return;
  state.showCloud = false;
  $('scaleCloud').hidden = true;
  $('reconstruct').textContent = 'Show reconstruction';
  status('Image 1 scene');
  for (const id of ['meshBtn', 'wireBtn', 'splatBtn', 'legend']) $(id).hidden = false;
  view.far = 200;
  setPOV();
}

$('reconstruct').onclick = () => {
  if (state.showCloud) return leaveCloud();
  busy('Matching views and triangulating points', async () => {
    if (!state.sfm) {
      const data = new FormData();
      for (const file of state.files) data.append('image', file);
      const res = await fetch('/api/reconstruct', { method: 'POST', body: data });
      if (!res.ok) throw fail((await res.json()).detail);
      state.sfm = await res.json();
    }
    showCloud();
  });
};

$('scaleCloud').onclick = () => busy('Estimating scale at matched features', async () => {
  const { anchors } = state.sfm;
  // Sample the central façade at actual triangulated features, avoiding the sky and margins.
  const chosen = new Set();
  for (const x of [.3, .5, .7]) for (const y of [.4, .55, .7]) {
    const dist = a => (x - a[0]) ** 2 + (y - a[1]) ** 2;
    const best = anchors.reduce((a, b) => dist(a) < dist(b) ? a : b);
    if (dist(best) < .1 ** 2) chosen.add(best);
  }
  if (chosen.size < 6) throw fail('Too few central features to estimate scale.');
  const points = [...chosen].map(([x_norm, y_norm]) => ({ x_norm, y_norm }));
  const doc = await callModel(PRESETS.depthPts[1], { points, firstOnly: true, maxTokens: 280 });
  const ratios = [];
  for (const el of doc.multi_modal || []) if (el.type === 'points_3d') {
    for (const c of el.coordinates) {
      if (!(Number.isFinite(c.depth) && c.depth > 0)) continue;
      const a = [...chosen].find(([x, y]) => Math.hypot(x - c.x_norm, y - c.y_norm) < .01);
      if (a) { ratios.push(c.depth / a[2]); chosen.delete(a); }
    }
  }
  if (ratios.length < 6) throw fail('Too few valid depth matches. Scale unchanged.');
  Object.assign(state.sfm, { scale: median(ratios), matched: ratios.length, model: doc.model });
  if (state.showCloud) showCloud();
}, true);

function showCloud() {
  const { points, colors, cameras, anchors, error, scale, matched, model } = state.sfm;
  const depth = median(anchors.map(a => a[2]));
  const factor = scale ?? 3 / depth;
  const size = depth * factor;
  clearGroup(cloud);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(points.flat(), 3));
  const rgb = colors.flatMap(([r, g, b]) => new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace).toArray());
  geo.setAttribute('color', new THREE.Float32BufferAttribute(rgb, 3));
  cloud.add(new THREE.Points(geo, new THREE.PointsMaterial({ vertexColors: true, size: 3, sizeAttenuation: false })));
  for (const [i, camera] of cameras.entries()) {
    const center = new THREE.Vector3(...camera.center);
    const corners = camera.rays.map(ray => new THREE.Vector3(...ray).multiplyScalar(depth * .065).add(center));
    const color = i ? 0x64d9ff : 0xffca57;
    cloud.add(line([...corners, corners[0]], color));
    for (const c of corners) cloud.add(line([center, c], color));
  }
  cloud.scale.set(factor, -factor, -factor);
  showFlat(false);
  state.showCloud = true;
  $('scaleCloud').hidden = false;
  $('reconstruct').textContent = 'Back to image 1 scene';
  for (const id of ['meshBtn', 'wireBtn', 'splatBtn', 'legend']) $(id).hidden = true;
  const baseline = new THREE.Vector3(...cameras.at(-1).center).length();
  const label = scale ? `Estimated first-to-last baseline ${(baseline * scale).toFixed(2)} m from ${matched} matches (${model})`
    : 'Relative scale · choose Estimate scale to query Molmo3';
  $('cloudInfo').textContent = `${cameras.length} cameras · ${points.length} points · ${error.toFixed(2)} px mean reprojection error. ${label}.`;
  status('Reconstruction ready. Gold is camera 1. Drag to orbit.');
  view.far = Math.max(200, size * 10);
  view.fov = 48; view.updateProjectionMatrix();
  view.position.set(size * .64, size * .38, size * .48);
  controls.target.set(0, 0, -size * .65); controls.update(); requestRender();
}

// ---------- views ----------
function setPOV() {
  // Stand at the model camera with its vertical FoV; orbit pivots around the scene's middle depth.
  view.position.set(0, 0, 0.001); view.fov = state.vfov; view.updateProjectionMatrix();
  controls.target.set(0, 0, -medianDepth()); controls.update(); requestRender();
}
function setOverview() {
  const d = sceneDepth();
  view.fov = 55; view.updateProjectionMatrix();
  view.position.set(d * 1.2, d * 0.8, d * 0.6); controls.target.set(0, 0, -d / 2); controls.update(); requestRender();
}
// Main view: the 3D scene, or the image with the 2D overlays (the same canvas as #preview, drawn large).
const flat = $('flat');
function showFlat(on) {
  leaveCloud();
  flat.hidden = !on; $('flatBtn').textContent = on ? '3D scene' : '2D image';
  if (on || !state.view) redraw(); else setView(0);  // the 3D scene is textured with image 1; redraw uploads it
}
$('flatBtn').onclick = () => showFlat(flat.hidden);
$('povBtn').onclick = () => { showFlat(false); setPOV(); };
$('orbitBtn').onclick = () => { showFlat(false); setOverview(); };
$('wireBtn').onclick = () => { wire = !wire; surface.traverse((o) => { if (o.material?.map) o.material.wireframe = wire; }); requestRender(); };
function showSurface(on) { surface.visible = on; $('meshBtn').textContent = on ? 'Hide surface' : 'Show surface'; requestRender(); }
$('meshBtn').onclick = () => showSurface(!surface.visible);
$('splatBtn').onclick = (e) => {
  if (!state.depth.length) return status('Run "Detect depth" first: the splats are built from the depth samples.', true);
  splatsOn = !splatsOn; e.target.textContent = splatsOn ? 'Mesh' : 'Splats';
  showSurface(!splatsOn); rebuildScene();
};

// Render on demand (camera moves, scene or texture changes, resize), not every frame.
let renderPending = false;
function requestRender() {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => { renderPending = false; renderer.render(state.showCloud ? cloud : scene, view); });
}
controls.addEventListener('change', requestRender);
new ResizeObserver(() => {
  const c = renderer.domElement;
  renderer.setSize(c.clientWidth, c.clientHeight, false); view.aspect = c.clientWidth / c.clientHeight; view.updateProjectionMatrix();
  requestRender();
}).observe(renderer.domElement);
window.app = { scene, results, state, depthAt };  // used by tests/e2e.py and devtools
setOverview();
