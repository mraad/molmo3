# /// script
# requires-python = "==3.12.*"
# dependencies = ["pycolmap==4.2.1"]
# ///
"""Isolated CPU reconstruction worker. Input is a temporary directory with images/0.png, 1.png, ..."""
import json
from pathlib import Path
import sys

import numpy as np
import pycolmap as colmap


def reconstruct(root):
    images, db, output = root / "images", root / "features.db", root / "sparse"
    output.mkdir()
    colmap.extract_features(db, images, device=colmap.Device.cpu)
    count = len(list(images.glob("*.png")))
    options = colmap.IncrementalPipelineOptions()
    matching = colmap.FeatureMatchingOptions()
    if count <= 3:
        # With two cameras every feature track has only two observations.
        options.triangulation.ignore_two_view_tracks = False
        options.mapper.init_min_num_inliers = 50
        options.mapper.init_min_tri_angle = 5
        matching.guided_matching = True
    colmap.match_exhaustive(db, matching_options=matching, device=colmap.Device.cpu)
    models = colmap.incremental_mapping(db, images, output, options=options)
    model = next((m for m in models.values() if m.num_reg_images() == count), None)
    if model is None:
        return
    views = sorted(model.images.values(), key=lambda im: int(Path(im.name).stem))
    first = views[0]
    reference = first.cam_from_world()
    cameras = []
    for im in views:
        camera = im.camera
        pose = reference * im.cam_from_world().inverse()
        corners = [[0, 0], [camera.width, 0], [camera.width, camera.height], [0, camera.height]]
        rays = camera.cam_from_img(np.array(corners, dtype=float))
        if not np.isfinite(rays).all():  # Strong distortion can make corner rays undefined.
            return
        cameras.append(dict(center=pose.translation.tolist(), rays=(pose.rotation * np.c_[rays, np.ones(4)]).tolist()))
    # Only observations in the reference image can transfer the metric depth scale.
    observations = {p.point3D_id: (p.xy / [first.camera.width, first.camera.height]).tolist()
                    for p in first.points2D if p.has_point3D()}
    points, colors, anchors = [], [], []
    for key, p in model.points3D.items():
        if p.error > 2:
            continue
        xyz = reference * p.xyz
        if key in observations and xyz[2] > 0:
            anchors.append([*observations[key], float(xyz[2])])
        points.append(xyz.tolist())
        colors.append(p.color.tolist())
    if len(anchors) < 6:
        return
    return dict(cameras=cameras, points=points, colors=colors, anchors=anchors,
                error=model.compute_mean_reprojection_error())


if __name__ == "__main__":
    scene = reconstruct(Path(sys.argv[1]))
    if scene:
        print(json.dumps(scene, allow_nan=False, separators=(",", ":")))
