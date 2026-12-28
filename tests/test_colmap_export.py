"""Use the COLMAP reader and an independent projection to check text exports."""

import json
from itertools import combinations

import numpy as np
from PIL import Image
import pycolmap as pc
import pytest
from scipy.spatial.transform import Rotation

from colmap_export import _prefer_long_tracks, camera_groups, export_model


def _scene(indices, seed):
    """Non-planar points, converging cameras and known radial distortion."""
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-2, -1.5, 5], [2, 1.5, 10], (250, 3))
    poses = np.stack([np.eye(4)] * 4)
    poses[:, :3, 3] = [[-1.6, 0, 0], [-.5, .6, .5], [.5, 0, -.2], [1.5, -.5, .2]]
    poses[:, :3, :3] = Rotation.from_euler("y", [[13], [5], [-4], [-12]], degrees=True).as_matrix()
    pixels = []
    for pose in poses:
        cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
        uv = cam[:, :2] / cam[:, 2:]
        distortion = 1 - .12 * (uv**2).sum(axis=1, keepdims=True)
        xy = 1150 * uv * distortion + [800, 600]
        pixels.append(xy + rng.normal(0, .08, xy.shape))
    # Give BA a biased initial guess, with no distortion parameters.
    poses[:, :3, 3] += rng.normal(0, .01, (4, 3))
    calibration = np.array([[1110, 0, 800], [0, 1110, 600], [0, 0, 1]])
    matches = {(i, j): np.column_stack((pixels[i], pixels[j]))
               for i, j in combinations(range(4), 2)}
    return dict(indices=indices, K=np.stack([calibration] * 4), c2w=poses, matches=matches)


def _check(directory):
    assert {p.name for p in directory.iterdir()} == {"cameras.txt", "images.txt", "points3D.txt"}
    model = pc.Reconstruction(directory)
    assert model.is_valid()
    assert model.num_cameras() == 1
    assert model.num_reg_images() == 4
    camera = next(iter(model.cameras.values()))
    assert (camera.width, camera.height) == (1600, 1200)
    np.testing.assert_allclose(camera.params[:3], [1150, 800, 600], atol=6)
    assert camera.params[3] == pytest.approx(-.12, abs=.01)
    assert model.num_points3D() > 200
    errors = []
    for pid, point in model.points3D.items():
        residuals = []
        np.testing.assert_array_equal(point.color, [10, 25, 50])
        assert point.track.length() >= 3
        for obs in point.track.elements:
            image = model.image(obs.image_id)
            feature = image.point2D(obs.point2D_idx)
            assert feature.point3D_id == pid
            projection = camera.img_from_cam(image.cam_from_world() * point.xyz)
            residuals.append(np.linalg.norm(projection - feature.xy))
        assert np.mean(residuals) == pytest.approx(point.error, abs=1e-8)
        errors.extend(residuals)
    assert len(errors) == sum(im.num_points2D() for im in model.images.values())
    return errors


def test_full_size_calibration_and_connected_groups(tmp_path):
    photos = [tmp_path / f"view{i}.png" for i in range(9)]
    for path in photos:
        Image.new("RGB", (1600, 1200), (10, 25, 50)).save(path)
    groups = [_scene([0, 2, 4, 6], 15), _scene([1, 3, 5, 7], 54)]
    info = export_model(photos, groups, tmp_path, {"versions": {"model": "synthetic"}}, lambda *_: None)
    json.dumps(info, allow_nan=False)
    assert info["metric"] is False
    assert info["photos_registered"] == [p.name for p in photos[:-1]]
    assert info["photos_unregistered"] == [photos[-1].name]
    assert len(info["components"]) == 2
    errors = _check(tmp_path / "sparse/0") + _check(tmp_path / "sparse/1")
    assert np.mean(errors) == pytest.approx(info["mean_reprojection_error_px"], abs=1e-8)
    assert np.median(errors) == pytest.approx(info["median_reprojection_error_px"], abs=1e-8)
    assert info["mean_track_length"] > 3.9
    assert info["mean_reprojection_error_px"] < .2


def test_camera_grouping_and_degenerate_matches(tmp_path):
    photos = [tmp_path / f"{i}.jpg" for i in range(4)]
    for i, path in enumerate(photos):
        exif = Image.Exif()
        exif[272] = "Other" if i == 2 else "Example"
        Image.new("RGB", (640 if i == 3 else 800, 600)).save(path, exif=exif)
    assert camera_groups(photos) == [1, 1, 2, 3]
    assert camera_groups(photos, False) == [1, 2, 3, 4]
    scene = _scene([0, 1, 2, 3], 12)
    scene["matches"] = {}
    with pytest.raises(ValueError, match="stable tracks"):
        export_model(photos, [scene], tmp_path, {}, lambda *_: None)


def test_redundant_pairs_do_not_displace_long_tracks_or_prune_bridges():
    poses = np.stack([np.eye(4)] * 4)
    poses[:, 0, 3] = np.arange(4)
    calibration = np.tile([500, 300, 250, 0], (4, 1))
    points = []
    for y in range(32):
        track = {i: [300 - 50 * i, 250 + 50 * y] for i in range(3)}
        points.append((track, [0, y, 10]))
    points.extend([
        ({0: [300, 250], 1: [250, 252]}, [0, 0, 10]),  # redundant and inaccurate
        ({0: [300, 250], 1: [250, 250]}, [0, 0, 10]),  # redundant but accurate
        ({2: [200, 250], 3: [150, 252]}, [0, 0, 10]),  # sole bridge
    ])
    assert _prefer_long_tracks(points, poses, calibration) == points[:32] + [points[34], points[33]]
