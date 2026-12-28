"""Audit an unpacked Studio export with a separate text parser and projection."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.startswith("#"):
                yield line.split()


def check(ok, context):
    if not ok:
        raise ValueError(f"Invalid export near {context}")


def verify(export):
    meta = json.loads((export / "export.json").read_text(encoding="utf-8"))
    registered, errors, lengths = set(), [], []
    for group in meta["components"]:
        root = export / group["model"]
        cameras, images, observed = {}, {}, {}
        for cid, model, w, h, *p in lines(root / "cameras.txt"):
            check(model == "SIMPLE_RADIAL" and len(p) == 4, cid)
            cameras[cid] = ((int(w), int(h)), np.array(p, dtype=float))
        rows = lines(root / "images.txt")
        for iid, qw, qx, qy, qz, tx, ty, tz, cid, name in rows:
            size, intrinsics = cameras[cid]
            with Image.open(export / "images" / name) as image:
                check(image.size == size and name not in registered, name)
            registered.add(name)
            rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            images[iid] = rot, np.array([tx, ty, tz], float), intrinsics
            data = next(rows)
            check(len(data) % 3 == 0, name)
            for i in range(0, len(data), 3):
                x, y, pid = data[i:i+3]
                observed[iid, i//3] = pid, np.array([x, y], float)
        for pid, x, y, z, r, g, b, error, *track in lines(root / "points3D.txt"):
            check(len(track) >= 4 and len(set(track[::2])) * 2 == len(track), pid)
            xyz = np.array([x, y, z], float)
            residuals = []
            for iid, idx in zip(track[::2], track[1::2]):
                target, xy = observed.pop((iid, int(idx)))
                rot, t, (f, cx, cy, k) = images[iid]
                cam = rot @ xyz + t
                check(target == pid and cam[2] > 0, pid)
                uv = cam[:2] / cam[2]
                pixel = f * (1 + k * (uv @ uv)) * uv + [cx, cy]
                residuals.append(np.linalg.norm(pixel - xy))
            check(abs(np.mean(residuals) - float(error)) < 1e-6, pid)
            errors.extend(residuals)
            lengths.append(len(residuals))
        check(not observed, root)
    check(registered == set(meta["photos_registered"]), "registered images")
    check(registered | set(meta["photos_unregistered"]) ==
          {p.name for p in (export / "images").iterdir()}, "input images")
    metrics = dict(mean_reprojection_error_px=np.mean(errors),
                   median_reprojection_error_px=np.median(errors),
                   mean_track_length=np.mean(lengths),
                   num_points3D=len(lengths), num_observations=len(errors))
    for key, value in metrics.items():
        check(abs(meta[key] - value) < 1e-6, key)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(verify(parser.parse_args().export), indent=2))
