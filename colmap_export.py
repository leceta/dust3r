"""Turn MASt3R's pairwise measurements into independently adjusted COLMAP models.

All coordinates received here refer to the unchanged photo raster, with the
first pixel centered at (0.5, 0.5). The dense network output is never a BA input.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap as pc
from vertical import level_model


def camera_groups(paths: list[Path], shared_intrinsics: bool = True) -> list[int]:
    """Return one camera ID per file, separating known changes in optics."""
    groups = {}
    ids = []
    for path in paths:
        with Image.open(path) as photo:
            tags = photo.getexif()
            detail = tags.get_ifd(0x8769)
            # Make, model, body serial, lens model/serial, focal length,
            # 35mm-equivalent focal length and digital zoom.
            fields = (271, 272, 42033, 42036, 42037, 37386, 41989, 41988)
            optics = tuple(str(detail.get(k, tags.get(k, ""))) for k in fields)
            key = (photo.size, optics) if shared_intrinsics else len(ids)
            ids.append(groups.setdefault(key, len(groups) + 1))
    return ids


def _merge_matches(matches, sizes):
    """Join repeated keypoints without ever merging two distinct pixels of one view."""
    parents = {}
    groups = {}

    def root(view, xy):
        key = (view, *xy)
        if key not in parents:
            groups[key] = {view: xy}
            parents[key] = key
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for (i, j), pairs in matches.items():
        if i == j:
            continue
        pairs = np.asarray(pairs, dtype=float).reshape(-1, 4)
        valid = ((pairs >= 0) & (pairs < (*sizes[i], *sizes[j]))).all(axis=1)
        for row in pairs[valid]:
            a, b = root(i, row[:2]), root(j, row[2:])
            if a == b or groups[a].keys() & groups[b].keys():
                continue
            if len(groups[a]) < len(groups[b]):
                a, b = b, a
            parents[b] = a
            groups[a].update(groups.pop(b))
    return sorted((t for t in groups.values() if len(t) >= 2), key=len, reverse=True)


def _measurements(tracks):
    """Flat arrays of observation indices into the point and camera arrays."""
    pid = np.repeat(np.arange(len(tracks)), [len(t) for t in tracks])
    vid = np.array([i for track in tracks for i in track], dtype=int)
    xy = np.array([p for track in tracks for p in track.values()])
    return pid, vid, xy


def _triangulate(tracks, poses, params, sizes):
    """Intersect all rays of each track and gate outliers in network pixel units."""
    if not tracks:
        return []
    pid, vid, xy = _measurements(tracks)
    focal, cx, cy, _ = params[vid].T
    rays = np.column_stack(((xy[:, 0] - cx) / focal, (xy[:, 1] - cy) / focal, np.ones(len(xy))))
    rays = np.einsum("nij,nj->ni", poses[vid, :3, :3], rays)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    orthogonal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    normal = np.zeros((len(tracks), 3, 3))
    rhs = np.zeros((len(tracks), 3))
    np.add.at(normal, pid, orthogonal)
    np.add.at(rhs, pid, np.einsum("nij,nj->ni", orthogonal, poses[vid, :3, 3]))
    # Nearly coincident rays have unobservable depth.
    valid = np.linalg.eigvalsh(normal)[:, 0] > 1e-5
    xyz = np.zeros_like(rhs)
    xyz[valid] = np.linalg.solve(normal[valid], rhs[valid, :, None])[:, :, 0]
    points = np.einsum("nji,nj->ni", poses[vid, :3, :3], xyz[pid] - poses[vid, :3, 3])
    pixels = points[:, :2] * focal[:, None] / np.maximum(points[:, 2:], 1e-12) + params[vid, 1:3]
    err = np.linalg.norm(xy - pixels, axis=1)
    good = (points[:, 2] > 0) & (err < np.maximum(8, np.max(sizes[vid], axis=1) * 0.025))
    np.logical_and.at(valid, pid, good)
    return [(tracks[k], xyz[k]) for k in np.flatnonzero(valid)]


def _connected(points):
    """Require repeated evidence for each link, then split disconnected groups."""
    counts = Counter(pair for track, _ in points for pair in combinations(sorted(track), 2))
    neighbors = defaultdict(set)
    for (a, b), count in counts.items():
        if count >= 8:
            neighbors[a].add(b)
            neighbors[b].add(a)
    remaining = set(neighbors)
    while remaining:
        todo = {min(remaining)}
        group = set()
        while todo:
            v = todo.pop()
            group.add(v)
            todo.update(neighbors[v] - group)
        remaining -= group
        subset = [(track, xyz) for track, xyz in points if track.keys() <= group]
        # A few long tracks may cross a weak bridge. Removing those tracks
        # can expose another unsupported edge inside a provisional group.
        if len(subset) != len(points):
            yield from _connected(subset)
        elif len(subset) >= 8:
            yield sorted(group), subset


def _prefer_long_tracks(points, poses, params):
    """Keep essential two-view links, gate redundant ones at one original pixel."""
    support = Counter(pair for t, _ in points if len(t) >= 3 for pair in combinations(sorted(t), 2))
    keep, redundant = [], []
    for t, xyz in points:
        if len(t) == 2 and support[tuple(sorted(t))] >= 32:
            redundant.append((t, xyz))
        else:
            keep.append((t, xyz))
    if not redundant:
        return keep
    pid, vid, xy = _measurements([t for t, _ in redundant])
    xyz = np.asarray([p for _, p in redundant])
    camera = np.einsum("nji,nj->ni", poses[vid, :3, :3], xyz[pid] - poses[vid, :3, 3])
    uv = camera[:, :2] / camera[:, 2:]
    f, cx, cy, k = params[vid].T
    radial = f * (1 + k * (uv**2).sum(axis=1))
    predicted = uv * radial[:, None] + np.column_stack((cx, cy))
    valid = (np.linalg.norm(predicted - xy, axis=1) <= 1.).reshape(-1, 2).all(axis=1)
    keep.extend(redundant[i] for i in np.flatnonzero(valid))
    return keep


def _model(views, points, paths, sizes, groups, poses, params, colors=None):
    """Create one trivial frame per photo and compact zero-based feature indices."""
    rec = pc.Reconstruction()
    keypoints = defaultdict(list)
    tracks = []
    for measurements, _ in points:
        track = pc.Track()
        for i, xy in measurements.items():
            track.add_element(i + 1, len(keypoints[i]))
            keypoints[i].append(xy)
        tracks.append(track)
    for i in views:
        cid = int(groups[i])
        if not rec.exists_camera(cid):
            w, h = sizes[i]
            camera = pc.Camera(camera_id=cid, model="SIMPLE_RADIAL", width=w,
                               height=h, params=params[i])
            rec.add_camera_with_trivial_rig(camera)
        image = pc.Image(paths[i].name, np.asarray(keypoints[i]).reshape(-1, 2), cid, i + 1)
        rec.add_image_with_trivial_frame(image, pc.Rigid3d(np.linalg.inv(poses[i])[:3]))
    for n, (track, (_, xyz)) in enumerate(zip(tracks, points)):
        if colors is None:
            rec.add_point3D(xyz, track)
        else:
            rec.add_point3D(xyz, track, colors[n])
    return rec


def _adjust(rec, scale, final):
    """Robust Ceres solve, followed by a positive-depth and parallax test."""
    config = pc.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = pc.BundleAdjustmentOptions(
        print_summary=False, refine_principal_point=False,
        refine_extra_params=final, refine_focal_length=final,
    )
    options.ceres.loss_function_type = pc.LossFunctionType.SOFT_L1
    options.ceres.loss_function_scale = max(1., scale * (0.6 if final else 1.5))
    options.ceres.solver_options.max_num_iterations = 60 if final else 30
    options.ceres.solver_options.function_tolerance = 1e-7
    adjuster = pc.create_default_bundle_adjuster(options, config, rec)
    if not adjuster.solve().is_solution_usable():
        return []
    manager = pc.ObservationManager(rec)
    manager.filter_all_points3D(max(2.5, scale * (1.75 if final else 3.)), 0.6)
    return [
        ({e.image_id - 1: rec.image(e.image_id).point2D(e.point2D_idx).xy.copy()
          for e in p.track.elements}, p.xyz.copy())
        for p in rec.points3D.values()
    ]


def _colors(paths, points):
    """Sample original rasters, opening at most one full resolution photo at a time."""
    pid, vid, xy = _measurements([track for track, _ in points])
    colors = np.zeros((len(points), 3))
    for i in np.unique(vid):
        mask = vid == i
        x, y = xy[mask].astype(int).T
        with Image.open(paths[i]) as photo:
            pixels = np.asarray(photo.convert("RGB"))
            colors[pid[mask]] += pixels[y, x]
        del pixels
    return np.rint(colors / np.bincount(pid)[:, None]).astype(np.uint8)


def _write_and_check(rec, directory):
    """Use COLMAP's own writer and load the exact three-file model being shipped."""
    rec.update_point_3d_errors()
    directory.mkdir(parents=True)
    rec.write_text(directory)
    # One photo per trivial frame. The legacy layout reconstructs these on load.
    for generated in ("rigs.txt", "frames.txt"):
        (directory / generated).unlink(missing_ok=True)
    saved = pc.Reconstruction()
    saved.read_text(directory)
    if not saved.is_valid() or any(saved.image(i).name != im.name for i, im in rec.images.items()):
        raise ValueError("The exported COLMAP model could not be read back correctly.")
    errors = []
    for image in saved.images.values():
        obs = image.points2D
        xyz = np.array([saved.point3D(p.point3D_id).xyz for p in obs])
        xy = np.array([p.xy for p in obs])
        pose = image.cam_from_world().matrix()
        camera_xyz = xyz @ pose[:, :3].T + pose[:, 3]
        if (camera_xyz[:, 2] <= 0).any():
            raise ValueError("Invalid 3D point behind a camera after refinement.")
        uv = camera_xyz[:, :2] / camera_xyz[:, 2:]
        f, cx, cy, k = saved.camera(image.camera_id).params
        predicted = f * uv * (1 + k * (uv**2).sum(axis=1, keepdims=True)) + [cx, cy]
        errors.extend(np.linalg.norm(predicted - xy, axis=1))
    lengths = [p.track.length() for p in saved.points3D.values()]
    if len(errors) != sum(lengths) or not np.isfinite(errors).all():
        raise ValueError("Invalid tracks in exported COLMAP reconstruction.")
    return errors, lengths


def _stats(errors, lengths):
    return dict(mean_reprojection_error_px=float(np.mean(errors)),
                median_reprojection_error_px=float(np.median(errors)),
                mean_track_length=float(np.mean(lengths)),
                num_points3D=len(lengths), num_observations=len(errors),
                tracks_in_three_or_more_views=sum(n >= 3 for n in lengths))


def export_model(paths, components, export_dir, settings, progress):
    """Export independent registered groups. The caller owns images/ and export.json."""
    camera_ids = camera_groups(paths, settings.get("shared_intrinsics", True))
    all_errors, all_lengths, models = [], [], []
    registered = set()
    for source, component in enumerate(components):
        def report(fraction, message):
            progress((source + fraction) / len(components), message)

        report(0., "Joining matching pixels into tracks")
        indices = component["indices"]
        photos = [paths[i] for i in indices]
        groups = np.array([camera_ids[i] for i in indices])
        sizes = []
        for path in photos:
            with Image.open(path) as photo:
                sizes.append(photo.size)
        sizes = np.asarray(sizes)
        poses = np.asarray(component["c2w"], dtype=float).copy()
        K = np.asarray(component["K"], dtype=float)
        # Rounding an aspect-preserving resize can produce slightly different
        # recovered fx and fy. SIMPLE_RADIAL assumes square sensor pixels.
        params = np.column_stack(((K[:, 0, 0] + K[:, 1, 1]) / 2, K[:, :2, 2], np.zeros(len(K))))
        for cid in np.unique(groups):
            params[groups == cid] = np.median(params[groups == cid], axis=0)
        tracks = _merge_matches(component["matches"], sizes)
        report(.15, "Triangulating multi-view tracks")
        points = _triangulate(tracks, poses, params, sizes)
        args = photos, sizes, groups, poses, params
        for final in (False, True):
            report(.55 if final else .25, "Refining focal length, distortion and geometry" if final
                   else "Refining camera poses and filtering outliers")
            retained = []
            for views, subset in _connected(points):
                rec = _model(views, subset, *args)
                scale = np.median(sizes[views].max(axis=1)) / 512
                adjusted = _adjust(rec, scale, final)
                if not adjusted:
                    continue
                for i in views:
                    poses[i, :3] = rec.image(i + 1).cam_from_world().inverse().matrix()
                    params[i] = rec.camera(groups[i]).params
                retained.extend(_prefer_long_tracks(adjusted, poses, params) if final else adjusted)
            points = retained

        report(.85, "Sampling original colors and verifying COLMAP export")
        for views, subset in _connected(points):
            if not np.isfinite(params[views]).all() or (params[views, 0] <= 0).any():
                continue
            rec = _model(views, subset, *args, colors=_colors(photos, subset))
            _, orientation = level_model(rec, {p.name: p for p in photos})
            name = f"sparse/{len(models)}"
            errors, lengths = _write_and_check(rec, export_dir / name)
            image_indices = [indices[i] for i in views]
            registered.update(image_indices)
            all_errors.extend(errors)
            all_lengths.extend(lengths)
            models.append(dict(model=name, image_indices=image_indices,
                               source_component=source, **orientation, **_stats(errors, lengths)))
    if not models:
        raise ValueError("Insufficient stable tracks for bundle adjustment. "
                         "Use more overlapping photos taken from different positions.")
    progress(1., "COLMAP model verified")
    return dict(
        versions={**settings.get("versions", {}), "pycolmap": pc.__version__},
        metric=False, frame="Independent similarity frame per component, arbitrary scale",
        reprojection_error="Euclidean distance per observation in original pixels",
        bundle_adjustment="Ceres, SIMPLE_RADIAL, poses, focal length, k1 and points",
        photos_registered=[p.name for i, p in enumerate(paths) if i in registered],
        photos_unregistered=[p.name for i, p in enumerate(paths) if i not in registered],
        components=models, **_stats(all_errors, all_lengths),
    )
