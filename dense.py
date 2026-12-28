"""Place MASt3R depth in the refined model through each photo's adjusted camera.

Bundle adjustment bends long camera paths slightly, for example to close a loop
around a building. One rigid transform of the initial cloud cannot follow that and
shows walls twice. Here every photo keeps its own depth map, but its rays come from
the refined camera and its depth is scaled to the refined tracks it observes.
"""
import numpy as np
from scipy.spatial import cKDTree

MIN_TRACKS = 30     # Fewer refined observations cannot fix a photo's depth reliably.
NEIGHBORS = 24      # Tracks averaged for the smooth depth correction.
MAX_SPREAD = .15    # Typical relative depth disagreement that rejects a photo.


def depth_correction(pixels, depth, observed, observed_depth, radius):
    """Smooth log scale per dense pixel, from refined tracks at matching pixels."""
    distance, nearest = cKDTree(pixels).query(observed, distance_upper_bound=radius)
    found = np.isfinite(distance) & (observed_depth > 0)
    if found.sum() < MIN_TRACKS:
        return None
    anchors = observed[found]
    ratio = np.log(observed_depth[found] / depth[nearest[found]])
    center = np.median(ratio)
    spread = np.median(abs(ratio - center))
    if spread > MAX_SPREAD:
        return None
    # Tracks across a depth edge disagree strongly. They must not bend the surface.
    keep = abs(ratio - center) <= max(4 * spread, .02)
    anchors, ratio = anchors[keep], ratio[keep] - center
    k = min(NEIGHBORS, len(anchors))
    distance, nearest = cKDTree(anchors).query(pixels, k=k)
    # Fall back to the photo's overall scale away from any track.
    reach = 16 * radius
    weight = np.exp(-.5 * (distance / reach)**2)
    return center + (weight * ratio[nearest]).sum(axis=1) / (weight.sum(axis=1) + 1)


def place(model, names, source):
    """Return refined positions, colors and the number of photos used."""
    lookup = {names[i]: n for n, i in enumerate(source["indices"])}
    cloud, colors, views = (np.asarray(source[k]) for k in ("dense_xyz", "dense_rgb", "dense_view"))
    limits = np.searchsorted(views, np.arange(len(lookup) + 1))
    xyz, rgb, used = [], [], 0
    for image in sorted(model.images.values(), key=lambda im: im.image_id):
        n = lookup[image.name]
        part = slice(limits[n], limits[n+1])
        initial = np.asarray(source["c2w"][n], dtype=float)
        points = (cloud[part] - initial[:3, 3]) @ initial[:3, :3]
        projected = points @ np.asarray(source["K"][n]).T
        pixels, depth = projected[:, :2] / projected[:, 2:], points[:, 2]
        camera = model.cameras[image.camera_id]
        pose = image.cam_from_world().matrix()
        tracks = [p for p in image.points2D if p.has_point3D()]
        if len(tracks) < MIN_TRACKS or len(points) < MIN_TRACKS:
            continue
        observed = np.array([p.xy for p in tracks])
        world = np.array([model.point3D(p.point3D_id).xyz for p in tracks])
        observed_depth = world @ pose[2, :3] + pose[2, 3]
        radius = 1.5 * max(camera.width, camera.height) / 512
        scale = depth_correction(pixels, depth, observed, observed_depth, radius)
        if scale is None:
            continue
        rays = np.column_stack((camera.cam_from_img(pixels), np.ones(len(pixels))))
        placed = (rays * (depth * np.exp(scale))[:, None] - pose[:, 3]) @ pose[:, :3]
        valid = np.isfinite(placed).all(axis=1)
        xyz.append(placed[valid].astype(np.float32))
        rgb.append(colors[part][valid])
        used += 1
    if not xyz:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8), 0
    return np.concatenate(xyz), np.concatenate(rgb), used
