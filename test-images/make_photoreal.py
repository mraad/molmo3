#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.11.*"
# dependencies = ["bpy==5.0.1", "pillow"]
# [tool.uv]
# exclude-newer = "2026-12-07T00:00:00Z"
# ///
"""Render test-images/photoreal_toast.png with Blender Cycles: a toaster, two slices of bread on a plate and a jar of
strawberry jam on a wooden counter in front of a tiled wall. Procedural materials only, no downloaded assets.

    test-images/make_photoreal.py [--samples 512] [--preview] [--out PATH]

Needs an NVIDIA GPU for a fast render (OptiX), else Cycles uses the CPU. On the AWS nodes run it with
`env -u LD_LIBRARY_PATH`. Prints the ground truth: the camera FoV and the depth (along the camera axis) of each object's
bounding-box center, in meters.
"""
import argparse, json, math, os, tempfile
import bpy
import bmesh  # importable only after bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--samples", type=int, default=512)
ap.add_argument("--preview", action="store_true", help="small, fast render to check the scene")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "photoreal_toast.png"))
a = ap.parse_args()

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
W, H = (800, 600) if a.preview else (1600, 1200)
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.engine = "CYCLES"
scene.cycles.samples = 64 if a.preview else a.samples
scene.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "OPTIX"; prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == "OPTIX"]
    for d in prefs.devices:
        d.use = d in gpus[:1]  # one GPU is enough for one frame
    scene.cycles.device = "GPU" if gpus else "CPU"
except Exception:  # no NVIDIA GPU: render on the CPU
    scene.cycles.device = "CPU"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = -0.6


# ---------- material helpers ----------
def material(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    return m, nt, bsdf


def setin(bsdf, **kw):
    for k, v in kw.items():
        name = k.replace("_", " ")
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = v


def node(nt, kind, **props):
    n = nt.nodes.new(kind)
    for k, v in props.items():
        name = k.replace("_", " ")  # socket names have spaces; node properties have underscores
        if name in n.inputs:
            n.inputs[name].default_value = v
        else:
            setattr(n, k, v)
    return n


def ramp(nt, stops):
    r = nt.nodes.new("ShaderNodeValToRGB"); el = r.color_ramp.elements
    el[0].position, el[0].color = stops[0]; el[1].position, el[1].color = stops[-1]
    for pos, col in stops[1:-1]:
        e = el.new(pos); e.color = col
    return r


def rgba(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (1,)


def link(nt, a, b):
    nt.links.new(a, b)


def mix_color(nt, a, b, factor, blend="MIX"):
    """Color mix. The Mix node repeats the names A, B and Result for float, vector and color sockets, so take the color ones by index."""
    m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = blend
    for sock, val in ((m.inputs[0], factor), (m.inputs[6], a), (m.inputs[7], b)):
        if isinstance(val, (int, float)):
            sock.default_value = val
        elif isinstance(val, tuple):
            sock.default_value = val
        else:
            nt.links.new(val, sock)
    return m.outputs[2]


def bump(nt, bsdf, height, strength, distance=0.001):
    b = node(nt, "ShaderNodeBump", Strength=strength, Distance=distance)
    link(nt, height, b.inputs["Height"]); link(nt, b.outputs["Normal"], bsdf.inputs["Normal"])


def wood():
    """Oak planks along X: streaked grain, a darker seam between planks, satin finish."""
    m, nt, bsdf = material("oak planks")
    tc = node(nt, "ShaderNodeTexCoord")
    grain_map = node(nt, "ShaderNodeMapping"); grain_map.inputs["Scale"].default_value = (0.7, 45.0, 1.0)
    link(nt, tc.outputs["Object"], grain_map.inputs["Vector"])
    grain = node(nt, "ShaderNodeTexNoise", Scale=2.5, Detail=14.0, Roughness=0.7, Distortion=0.4)
    link(nt, grain_map.outputs["Vector"], grain.inputs["Vector"])
    fine_map = node(nt, "ShaderNodeMapping"); fine_map.inputs["Scale"].default_value = (2.0, 300.0, 1.0)
    link(nt, tc.outputs["Object"], fine_map.inputs["Vector"])
    fine = node(nt, "ShaderNodeTexNoise", Scale=3.0, Detail=4.0)
    link(nt, fine_map.outputs["Vector"], fine.inputs["Vector"])
    mixg = node(nt, "ShaderNodeMix", data_type="FLOAT"); mixg.inputs["Factor"].default_value = 0.3
    link(nt, grain.outputs["Fac"], mixg.inputs["A"]); link(nt, fine.outputs["Fac"], mixg.inputs["B"])
    col = ramp(nt, [(0.3, rgba("#3a1f0c")), (0.45, rgba("#5e3517")), (0.55, rgba("#7b4820")), (0.7, rgba("#94592a"))])
    link(nt, mixg.outputs["Result"], col.inputs["Fac"])
    planks = node(nt, "ShaderNodeTexBrick", Scale=1.0, Mortar_Size=0.0012, Mortar_Smooth=0.3, Brick_Width=1.1, Row_Height=0.11, offset=0.37)
    planks.inputs["Color1"].default_value = (1, 1, 1, 1); planks.inputs["Color2"].default_value = (0.86, 0.8, 0.74, 1)
    planks.inputs["Mortar"].default_value = (0.12, 0.08, 0.05, 1)
    link(nt, tc.outputs["Object"], planks.inputs["Vector"])
    link(nt, mix_color(nt, col.outputs["Color"], planks.outputs["Color"], 1.0, "MULTIPLY"), bsdf.inputs["Base Color"])
    rough = node(nt, "ShaderNodeMapRange"); rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.3, 0.5
    link(nt, grain.outputs["Fac"], rough.inputs["Value"]); link(nt, rough.outputs["Result"], bsdf.inputs["Roughness"])
    setin(bsdf, Coat_Weight=0.08, Coat_Roughness=0.25)
    seam = node(nt, "ShaderNodeMath", operation="SUBTRACT"); seam.inputs[0].default_value = 1.0
    link(nt, planks.outputs["Fac"], seam.inputs[1])
    hb = node(nt, "ShaderNodeMath", operation="ADD"); link(nt, seam.outputs[0], hb.inputs[0])
    sc = node(nt, "ShaderNodeMath", operation="MULTIPLY"); sc.inputs[1].default_value = 0.05
    link(nt, fine.outputs["Fac"], sc.inputs[0]); link(nt, sc.outputs[0], hb.inputs[1])
    bump(nt, bsdf, hb.outputs[0], 0.4, 0.001)
    return m


def tiles():
    m, nt, bsdf = material("subway tile")
    tc = node(nt, "ShaderNodeTexCoord")
    br = node(nt, "ShaderNodeTexBrick", Scale=1.0, Mortar_Size=0.004, Mortar_Smooth=0.4, Bias=0.0,
              Brick_Width=0.15, Row_Height=0.075, offset=0.5)
    br.inputs["Color1"].default_value = rgba("#f3f1ec"); br.inputs["Color2"].default_value = rgba("#e9e6df")
    br.inputs["Mortar"].default_value = rgba("#b9b4aa")
    mp = node(nt, "ShaderNodeMapping"); mp.inputs["Rotation"].default_value = (math.pi / 2, 0, 0)  # wall is the XZ plane
    link(nt, tc.outputs["Object"], mp.inputs["Vector"]); link(nt, mp.outputs["Vector"], br.inputs["Vector"])
    link(nt, br.outputs["Color"], bsdf.inputs["Base Color"])
    inv = node(nt, "ShaderNodeMath", operation="SUBTRACT"); inv.inputs[0].default_value = 1.0
    link(nt, br.outputs["Fac"], inv.inputs[1])
    setin(bsdf, Roughness=0.12, Coat_Weight=0.3, Coat_Roughness=0.05)
    bump(nt, bsdf, inv.outputs[0], 0.5, 0.002)
    return m


def steel():
    m, nt, bsdf = material("brushed steel")
    tc = node(nt, "ShaderNodeTexCoord")
    mp = node(nt, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0, 1.0, 900.0)
    link(nt, tc.outputs["Object"], mp.inputs["Vector"])
    n = node(nt, "ShaderNodeTexNoise", Scale=4.0, Detail=4.0)
    link(nt, mp.outputs["Vector"], n.inputs["Vector"])
    rough = node(nt, "ShaderNodeMapRange"); rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.16, 0.3
    link(nt, n.outputs["Fac"], rough.inputs["Value"]); link(nt, rough.outputs["Result"], bsdf.inputs["Roughness"])
    smudge = node(nt, "ShaderNodeTexNoise", Scale=9.0, Detail=2.0)
    sm = node(nt, "ShaderNodeMapRange"); sm.inputs["From Min"].default_value, sm.inputs["From Max"].default_value = 0.55, 0.75
    sm.inputs["To Min"].default_value, sm.inputs["To Max"].default_value = 0.0, 0.12
    link(nt, smudge.outputs["Fac"], sm.inputs["Value"])
    add = node(nt, "ShaderNodeMath", operation="ADD"); link(nt, rough.outputs["Result"], add.inputs[0]); link(nt, sm.outputs["Result"], add.inputs[1])
    link(nt, add.outputs[0], bsdf.inputs["Roughness"])
    setin(bsdf, Base_Color=rgba("#cfd2d6"), Metallic=1.0, Anisotropic=0.6)
    return m


def plain(name, color, rough, **kw):
    m, nt, bsdf = material(name); setin(bsdf, Base_Color=rgba(color), Roughness=rough, **kw); return m


def crumb():
    m, nt, bsdf = material("bread crumb")
    v = node(nt, "ShaderNodeTexVoronoi", Scale=50.0, Randomness=1.0)
    n = node(nt, "ShaderNodeTexNoise", Scale=35.0, Detail=8.0)
    col = ramp(nt, [(0.2, rgba("#b08a55")), (0.5, rgba("#d6b885")), (0.8, rgba("#ecd9b0"))])
    link(nt, n.outputs["Fac"], col.inputs["Fac"])
    holes = node(nt, "ShaderNodeMapRange"); holes.inputs["From Min"].default_value, holes.inputs["From Max"].default_value = 0.05, 0.45
    link(nt, v.outputs["Distance"], holes.inputs["Value"])  # 0 in a pore, 1 on the crumb wall
    link(nt, mix_color(nt, rgba("#a07a48"), col.outputs["Color"], holes.outputs["Result"]), bsdf.inputs["Base Color"])  # pores darker
    setin(bsdf, Roughness=0.85, Subsurface_Weight=0.25, Subsurface_Radius=(0.004, 0.003, 0.002), Subsurface_Scale=0.01)
    pores = node(nt, "ShaderNodeMath", operation="POWER"); pores.inputs[1].default_value = 0.5
    link(nt, v.outputs["Distance"], pores.inputs[0])
    bump(nt, bsdf, pores.outputs[0], 0.45, 0.003)
    return m


def crust():
    m, nt, bsdf = material("bread crust")
    n = node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=6.0)
    col = ramp(nt, [(0.0, rgba("#5a2d0e")), (0.5, rgba("#8a4b1c")), (1.0, rgba("#b06a2c"))])
    link(nt, n.outputs["Fac"], col.inputs["Fac"]); link(nt, col.outputs["Color"], bsdf.inputs["Base Color"])
    setin(bsdf, Roughness=0.6)
    bump(nt, bsdf, n.outputs["Fac"], 0.3)
    return m


def glass():
    m, nt, bsdf = material("glass")
    setin(bsdf, Base_Color=(1, 1, 1, 1), Roughness=0.02, IOR=1.5, Transmission_Weight=1.0)
    return m


def jam():
    m, nt, bsdf = material("strawberry jam")
    n = node(nt, "ShaderNodeTexNoise", Scale=40.0, Detail=6.0)
    col = ramp(nt, [(0.0, rgba("#4a0410")), (0.6, rgba("#7d0a1c")), (1.0, rgba("#a3162a"))])
    link(nt, n.outputs["Fac"], col.inputs["Fac"]); link(nt, col.outputs["Color"], bsdf.inputs["Base Color"])
    setin(bsdf, Roughness=0.15, Subsurface_Weight=0.5, Subsurface_Radius=(0.02, 0.003, 0.002), Subsurface_Scale=0.02, Coat_Weight=0.5)
    bump(nt, bsdf, n.outputs["Fac"], 0.25)
    return m


def gingham():
    m, nt, bsdf = material("gingham")
    tc = node(nt, "ShaderNodeTexCoord")
    ch = node(nt, "ShaderNodeTexChecker", Scale=60.0)
    ch.inputs["Color1"].default_value = rgba("#c8102e"); ch.inputs["Color2"].default_value = rgba("#f6f2ee")
    link(nt, tc.outputs["Object"], ch.inputs["Vector"]); link(nt, ch.outputs["Color"], bsdf.inputs["Base Color"])
    weave = node(nt, "ShaderNodeTexWave", Scale=900.0, wave_type="BANDS")
    link(nt, tc.outputs["Object"], weave.inputs["Vector"])
    setin(bsdf, Roughness=0.9, Sheen_Weight=0.4)
    bump(nt, bsdf, weave.outputs["Fac"], 0.2)
    return m


def label_material(path):
    m, nt, bsdf = material("jar label")
    img = node(nt, "ShaderNodeTexImage"); img.image = bpy.data.images.load(path)
    link(nt, img.outputs["Color"], bsdf.inputs["Base Color"])
    setin(bsdf, Roughness=0.55)
    return m


def make_label(path):
    """The jar label as an image: cream paper, red borders, "Strawberry Jam" twice around the jar."""
    w, h = 2048, 512
    im = Image.new("RGB", (w, h), "#f6efdc"); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 26], fill="#a30f28"); d.rectangle([0, h - 26, w, h], fill="#a30f28")
    d.rectangle([0, 40, w, 46], fill="#c9a24a"); d.rectangle([0, h - 46, w, h - 40], fill="#c9a24a")
    def font(size, bold):
        for f in (f"/usr/share/fonts/truetype/dejavu/DejaVuSerif{'-Bold' if bold else '-Italic'}.ttf",
                  f"/usr/share/fonts/truetype/dejavu/DejaVuSerif{'-Bold' if bold else ''}.ttf"):
            if os.path.exists(f):
                return ImageFont.truetype(f, size)
        return ImageFont.load_default(size=size)
    for cx in (w // 4, 3 * w // 4):
        d.text((cx, 205), "Strawberry", font=font(130, True), fill="#7a0b1e", anchor="mm")
        d.text((cx, 345), "Jam", font=font(100, False), fill="#7a0b1e", anchor="mm")
    im.save(path)


# ---------- geometry helpers ----------
def cube(name, size, loc, mat, bevel=0.0, segments=6):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.object; o.name = name
    o.scale = size; bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL"); b.width = bevel; b.segments = segments; b.limit_method = "NONE"
    o.data.materials.append(mat); bpy.ops.object.shade_smooth()
    return o


def cyl(name, r, depth, loc, mat, bevel=0.0, fill="NGON", verts=96):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, end_fill_type=fill)
    o = bpy.context.object; o.name = name
    if bevel:
        b = o.modifiers.new("bevel", "BEVEL"); b.width = bevel; b.segments = 4; b.limit_method = "ANGLE"
    o.data.materials.append(mat); bpy.ops.object.shade_smooth()
    return o


def parent(objs, name, loc, rot_z):
    e = bpy.data.objects.new(name, None); scene.collection.objects.link(e)
    for o in objs:
        o.parent = e
    e.location, e.rotation_euler = loc, (0, 0, rot_z)
    return e


def slice_mesh(name, mats, thickness=0.013):
    """A bread slice: a dome-topped outline, extruded; faces get crumb, sides get crust."""
    w, h, pts = 0.056, 0.05, []
    for i in range(12):  # straight sides and bottom
        pts.append((-w + 2 * w * i / 11, -h))
    for i in range(1, 8):
        pts.append((w, -h + (h * 1.55) * i / 7))
    for i in range(1, 40):  # dome: two lobes, as a sandwich loaf
        t = math.pi * i / 40
        x = w * math.cos(t) * 1.04
        y = h * 0.55 + h * 0.75 * math.sin(t) * (1 - 0.12 * math.sin(2 * t) ** 2)
        pts.append((x, y))
    for i in range(1, 7):
        pts.append((-w, h * 0.55 - (h * 1.55) * i / 7))
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    vs = [bm.verts.new((x, y, 0)) for x, y in pts]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    bmesh.ops.translate(bm, vec=(0, 0, thickness), verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        face.material_index = 0 if abs(face.normal.z) > 0.5 else 1
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); scene.collection.objects.link(o)
    for m in mats:
        o.data.materials.append(m)
    b = o.modifiers.new("bevel", "BEVEL"); b.width = 0.0025; b.segments = 3
    s = o.modifiers.new("subsurf", "SUBSURF"); s.levels = s.render_levels = 1
    d = o.modifiers.new("solidify-free wobble", "DISPLACE")
    t = bpy.data.textures.new(name + " wobble", "CLOUDS"); t.noise_scale = 0.02; d.texture = t; d.strength = 0.0012
    bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_smooth()
    return o


# ---------- scene ----------
counter = cube("counter", (2.4, 1.2, 0.04), (0, 0.2, -0.02), wood(), bevel=0.004)
wall = cube("wall", (2.4, 0.02, 1.2), (0, 0.42, 0.6), tiles())

# Toaster: body with two real slots, black base, chrome lever, knob
st, black = steel(), plain("black plastic", "#08080a", 0.38, Specular_IOR_Level=0.25)
body = cube("toaster body", (0.28, 0.17, 0.18), (0, 0, 0.11), st, bevel=0.035, segments=10)
for y in (-0.034, 0.034):
    cut = cube("slot cutter", (0.205, 0.024, 0.2), (0, y, 0.2), st); cut.hide_render = cut.hide_viewport = True
    bo = body.modifiers.new("slot", "BOOLEAN"); bo.object = cut; bo.operation = "DIFFERENCE"
inside = cube("slot shadow", (0.2, 0.09, 0.004), (0, 0, 0.12), plain("dark inside", "#0a0806", 0.9))
base = cube("toaster base", (0.29, 0.18, 0.022), (0, 0, 0.011), black, bevel=0.008)
lever = cube("lever", (0.03, 0.04, 0.016), (0.155, 0.02, 0.15), plain("chrome", "#e8e8ea", 0.08, Metallic=1.0), bevel=0.006)
slotl = cube("lever slot", (0.004, 0.012, 0.12), (0.1405, 0.02, 0.1), black, bevel=0.002)
knob = cyl("knob", 0.014, 0.014, (0.147, 0.045, 0.06), black, bevel=0.003); knob.rotation_euler = (0, math.pi / 2, 0)
toaster = parent([body, inside, base, lever, slotl, knob], "toaster", (-0.15, 0.13, 0), math.radians(-18))
for o in (bpy.data.objects["slot cutter"], bpy.data.objects["slot cutter.001"]):
    o.parent = toaster

# Plate with two slices of bread
plate = cyl("plate", 0.13, 0.014, (0, 0, 0.007), plain("ceramic", "#f4f2ee", 0.08, Coat_Weight=0.6, Coat_Roughness=0.03), bevel=0.006)
bm_crumb, bm_crust = crumb(), crust()
b1 = slice_mesh("bread 1", [bm_crumb, bm_crust]); b1.location = (-0.035, 0.01, 0.016); b1.rotation_euler = (0, 0, math.radians(100))  # dome to the left: its outline shows
b2 = slice_mesh("bread 2", [bm_crumb, bm_crust]); b2.location = (0.035, -0.015, 0.026); b2.rotation_euler = (math.radians(4), math.radians(-3), math.radians(-70))
crumbs = []
for i, (x, y, z, r) in enumerate([(0.07, 0.05, 0.0165, 0.0025), (0.085, 0.035, 0.0165, 0.0018), (-0.07, -0.05, 0.0165, 0.002),
                                  (0.05, -0.07, 0.0165, 0.0015), (0.16, -0.1, 0.0015, 0.002), (0.18, -0.06, 0.0012, 0.0014)]):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=(x, y, z)); c = bpy.context.object
    c.name = f"crumb {i}"; c.scale = (1.0, 0.8, 0.6); c.data.materials.append(bm_crumb if i % 2 else bm_crust); crumbs.append(c)
dish = parent([plate, b1, b2] + crumbs[:4], "plate group", (0.06, -0.12, 0), 0)
for c in crumbs[4:]:
    c.location.x += 0.06; c.location.y -= 0.12

# Jam jar: glass shell, jam, label, gingham lid
label_png = os.path.join(tempfile.mkdtemp(), "label.png"); make_label(label_png)
jar_glass = cyl("jar glass", 0.043, 0.105, (0, 0, 0.0525), glass(), bevel=0.006)
sol = jar_glass.modifiers.new("walls", "SOLIDIFY"); sol.thickness = 0.003
jam_o = cyl("jam", 0.0395, 0.088, (0, 0, 0.047), jam(), bevel=0.004)
lab = cyl("label", 0.0435, 0.05, (0, 0, 0.05), label_material(label_png), fill="NOTHING")
lab.rotation_euler = (0, 0, math.radians(-100))  # one "Strawberry" faces the camera
lid = cyl("lid", 0.0465, 0.02, (0, 0, 0.113), gingham(), bevel=0.005)
jar = parent([jar_glass, jam_o, lab, lid], "jam jar", (0.27, 0.06, 0), 0)

# Light: a large soft window to the left, a dim fill to the right, a warm room
world = bpy.data.worlds.new("room"); scene.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = rgba("#cfd6de")
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.06
def area(name, loc, size, power, color):
    d = bpy.data.lights.new(name, "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y = size; d.energy = power; d.color = color
    o = bpy.data.objects.new(name, d); scene.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector((0.05, 0.05, 0.08)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
window = area("window", (-1.0, -0.3, 0.8), (0.5, 0.45), 75, (1.0, 0.95, 0.88))
fill = area("fill", (0.8, -0.6, 0.5), (0.6, 0.6), 4, (1.0, 0.9, 0.8))

# Camera: 42 mm on a full-frame sensor, f/4, focused on the bread
cd = bpy.data.cameras.new("camera"); cd.lens = 42; cd.sensor_width = 36; cd.sensor_fit = "HORIZONTAL"
cam = bpy.data.objects.new("camera", cd); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (0.03, -0.78, 0.36)
cam.rotation_euler = (Vector((0.04, 0.02, 0.07)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cd.dof.use_dof = True; cd.dof.focus_object = b2; cd.dof.aperture_fstop = 4.0

bpy.context.view_layer.update()
scene.render.filepath = a.out; scene.render.image_settings.file_format = "PNG"
bpy.ops.render.render(write_still=True)
import numpy as np  # bundled with bpy
img = np.asarray(Image.open(a.out).convert("RGB")).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W]; rr = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
img *= (1 - 0.18 * rr)[..., None]  # lens vignette
img += np.random.default_rng(3).normal(0, 2.2, img.shape)  # sensor grain
Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(a.out)


# ---------- ground truth ----------
def center(e):
    pts = [o.matrix_world @ Vector(c) for o in ([e] + list(e.children_recursive)) if o.type == "MESH" and not o.hide_render
           for c in o.bound_box]
    return sum(pts, Vector()) / len(pts) if pts else e.matrix_world.translation


def truth(o):
    c = center(o); p = cam.matrix_world.inverted() @ c; v = world_to_camera_view(scene, cam, c)
    return {"depth_m": round(-p.z, 3), "x_norm": round(v.x, 3), "y_norm": round(1 - v.y, 3)}


hfov = math.degrees(2 * math.atan(cd.sensor_width / 2 / cd.lens))
vfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * H / W))
print(a.out)
print(json.dumps({"hfov": round(hfov, 2), "vfov": round(vfov, 2), "toaster": truth(toaster), "bread_1": truth(b1),
                  "bread_2": truth(b2), "jam_jar": truth(jar), "device": scene.cycles.device}, indent=1))
