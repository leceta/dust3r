"""Estimate a common vertical in the adjusted scene, preserving raw photo pixels."""
import cv2
import numpy as np
from PIL import Image
import pycolmap as pc


def photo_up(orientation):
    # Display up expressed in the stored raster, including mirrored EXIF variants.
    if orientation in (5, 6):
        return np.array([-1., 0., 0.])
    if orientation in (7, 8):
        return np.array([1., 0., 0.])
    return np.array([0., 1. if orientation in (3, 4) else -1., 0.])


def _lines(photo, camera, up, rotation):
    photo.draft("L", (960, 960))
    thumb = photo.convert("L")
    thumb.thumbnail((1200, 1200))
    lines = cv2.createLineSegmentDetector().detect(np.asarray(thumb))[0]
    if lines is None:
        return None
    segments = lines.reshape(-1, 2, 2).astype(float)
    delta = segments[:, 1] - segments[:, 0]
    length = np.linalg.norm(delta, axis=1)
    keep = (length > 32) & (abs(delta @ up[:2]) > .8 * length)
    if not keep.any():
        return None
    # Each edge defines a plane through its two undistorted rays and the camera.
    pixels = (segments[keep] + .5) * ([camera.width, camera.height] / np.array(thumb.size))
    uv = camera.cam_from_img(pixels.reshape(-1, 2))
    rays = np.column_stack((uv, np.ones(len(uv)))).reshape(-1, 2, 3)
    normals = np.cross(rays[:, 0], rays[:, 1]) @ rotation.T
    norms = np.linalg.norm(normals, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    if not valid.any():
        return None
    return normals[valid] / norms[valid, None], length[keep][valid].clip(max=200)


def _vertical(normals, weights, prior):
    # Intersect pairs of planes, score agreement and refine with weighted SVD.
    rng = np.random.default_rng(42)
    a, b = rng.choice(len(weights), (2, 1200), p=weights / weights.sum())
    candidates = np.cross(normals[a], normals[b])
    candidates = candidates[np.linalg.norm(candidates, axis=1) > .12]
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    candidates *= np.sign(candidates @ prior)[:, None]
    candidates = candidates[candidates @ prior > .55]
    if not len(candidates):
        return None
    tolerance = np.sin(np.deg2rad(2))
    residual = normals @ candidates.T
    scores = weights @ np.maximum(0, 1 - (residual / tolerance)**2)
    up = candidates[np.argmax(scores)]
    for _ in range(4):
        w = weights * np.maximum(0, 1 - ((normals @ up) / tolerance)**2)
        if np.count_nonzero(w) < 6 or w.sum() < .25 * weights.sum():
            return None
        values, vectors = np.linalg.eigh((normals.T * w) @ normals)
        if values[1] < .005 * values[2]:
            return None
        up = vectors[:, 0] * np.sign(vectors[:, 0] @ prior)
    return up if up @ prior > .55 else None


def level_model(model, paths):
    directions, edges = [], []
    for image in sorted(model.images.values(), key=lambda im: im.image_id):
        rotation = image.cam_from_world().inverse().rotation.matrix()
        with Image.open(paths[image.name]) as photo:
            up = photo_up(photo.getexif().get(274, 1))
            directions.append(rotation @ up)
            lines = _lines(photo, model.camera(image.camera_id), up, rotation)
            if lines is not None:
                edges.append(lines)
    prior = np.sum(directions, axis=0)
    if np.linalg.norm(prior) < .1 * len(directions):
        prior = directions[0]
    prior /= np.linalg.norm(prior)
    up = _vertical(*(np.concatenate(v) for v in zip(*edges)), prior) if edges else None
    method = "photo orientation" if up is None else "vertical lines and photo orientation"
    if up is None:
        up = prior
    # Choose a horizontal X axis and complete a right-handed frame.
    axis = np.eye(3)[np.argmin(abs(up))]
    y = np.cross(up, axis)
    y /= np.linalg.norm(y)
    rotation = np.stack((np.cross(y, up), y, up))
    model.transform(pc.Sim3d(1., pc.Rotation3d(rotation), np.zeros(3)))
    return rotation, {"up_axis": "+Z", "vertical_estimate": method}
