"""Reconstruct one run, then build previews and a self-contained COLMAP archive."""

import json
from pathlib import Path
import platform
import shutil
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from dense import place
from server import VERSION, load_state, save_state


def write_dense(path, xyz, rgb):
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    points = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    points["xyz"], points["rgb"] = xyz, rgb
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        points.tofile(stream)


def write_preview(path, xyz, rgb):
    if len(xyz) > 500_000:
        sample = np.random.default_rng(42).choice(len(xyz), 500_000, replace=False)
        xyz, rgb = xyz[sample], rgb[sample]
    points = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgba", "u1", 4)])
    points["xyz"] = xyz
    points["rgba"][:, :3] = rgb
    points["rgba"][:, 3] = 255
    points.tofile(path)
    return len(xyz)


def build_preview(folder, names, index, info, source, single_model):
    import pycolmap

    model = pycolmap.Reconstruction()
    model.read_text(str(folder / "export" / info["model"]))
    images = sorted(model.images.values(), key=lambda im: names.index(im.name))
    poses = np.array([im.cam_from_world().inverse().matrix() for im in images])
    centers = poses[:, :, 3]
    cameras = []
    length = max(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max() * 0.15, 1e-8)
    for image, pose in zip(images, poses):
        cam = model.cameras[image.camera_id]
        w, h = cam.width, cam.height
        pixels = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
        rays = pixels @ np.linalg.inv(cam.calibration_matrix()).T
        corners = pose[:, 3] + (rays * length) @ pose[:, :3].T
        cameras.append(dict(name=image.name, center=pose[:, 3].tolist(), corners=corners.tolist()))

    # Follow each refined camera. When too few photos can be placed reliably, the
    # triangulated tracks are the only trustworthy representation of this model.
    dense = False
    if source.get("dense_view") is not None:
        xyz, rgb, used = place(model, names, source)
        dense = len(xyz) > 0 and 2 * used >= len(images)
    if not dense:
        xyz = np.array([p.xyz for p in model.points3D.values()])
        rgb = np.array([p.color for p in model.points3D.values()])
    if dense and single_model:
        write_dense(folder / "export" / "dense.ply", xyz, rgb)
    count = write_preview(folder / f"preview-{index}.bin", xyz, rgb)
    return {
        **info, "cameras": cameras, "point_count": count, "sparse_count": model.num_points3D(),
        "dense": dense, "dense_export": dense and single_model,
        "preview_url": f"/api/jobs/{folder.name}/preview/{index}",
    }


def archive(folder: Path) -> None:
    with ZipFile(folder / "export.zip", mode="w") as out:
        for path in sorted((folder / "export").rglob("*")):
            if path.is_file():
                compression = ZIP_DEFLATED if path.suffix in {".txt", ".json"} else ZIP_STORED
                out.write(path, path.relative_to(folder), compress_type=compression)


def run(folder: Path) -> None:
    state = load_state(folder)

    def report(value: float, message: str):
        state.update(status="running", progress=max(state["progress"], min(float(value), 0.999)),
                     message=str(message))
        save_state(folder, state)

    try:
        report(0.01, "Loading MASt3R")
        import engine

        export = folder / "export"
        paths = [export / "images" / name for name in state["names"]]
        components = engine.reconstruct(paths, folder / "work", state["settings"],
                                        lambda p, msg: report(0.01 + 0.72 * p, msg))
        if not components:
            raise ValueError("No views could be connected. Try photos with more overlap.")
        report(0.73, "Building multi-view tracks")
        from colmap_export import export_model

        versions = {"MASt3R Studio": VERSION, "python": platform.python_version(),
                    **components[0]["versions"]}
        settings = {**state["settings"], "versions": versions}
        metadata = export_model(paths, components, export, settings,
                                lambda p, msg: report(0.73 + 0.21 * p, msg))
        if not metadata["components"]:
            raise ValueError("Bundle adjustment recovered no models. Try more overlapping views.")
        metadata["input_photos"] = state["names"]
        metadata["settings"] = state["settings"]
        report(0.94, "Preparing 3D preview")
        previews = [
            build_preview(folder, state["names"], i, info, components[info["source_component"]],
                          len(metadata["components"]) == 1)
            for i, info in enumerate(metadata["components"])
        ]
        if previews[0]["dense_export"]:
            metadata["dense"] = {
                "file": "dense.ply", "model": "sparse/0",
                "registration": "MASt3R depth per photo, placed by its refined camera and scaled to refined tracks",
            }
        (export / "export.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        report(0.98, "Packaging export")
        archive(folder)
        result = {**metadata, "components": previews, "download_url": f"/api/jobs/{folder.name}/export.zip"}
        state.update(status="complete", progress=1.0, message="Reconstruction complete", result=result)
        save_state(folder, state)
        shutil.rmtree(folder / "work", ignore_errors=True)
    except Exception as exc:
        traceback.print_exc()
        message = str(exc).strip() or f"{type(exc).__name__}. Check runs/{folder.name}/worker.log."
        state.update(status="failed", message="Reconstruction failed", error=message, result=None)
        save_state(folder, state)
        raise SystemExit(1)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
