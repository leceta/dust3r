"""MASt3R 512 reconstruction. Each work directory belongs to a single job."""
from __future__ import annotations

import gc
import itertools
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "mast3r.pth"
MODEL = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
GRID_STEP = {"draft": 16, "standard": 8, "high": 4}
REVISION = "f5209afc300cec36239a7ac992263f36847bbba0"


def prepare(path, idx):
    """Use stored pixel orientation, independent of EXIF display rotation."""
    from dust3r.utils.image import ImgNorm, _resize_pil_image

    with Image.open(path) as raw:
        w, h = raw.size
        if min(w, h) / max(w, h) < 1 / 16:
            raise ValueError(f"{path.name} is too narrow for MASt3R 512")
        scaled = _resize_pil_image(raw.convert("RGB"), 512)
    sw, sh = scaled.size
    cw, ch = sw // 16 * 16, sh // 16 * 16
    if sw == sh:
        ch = cw * 3 // 4
    x, y = (sw - cw) // 2, (sh - ch) // 2
    crop = scaled.crop((x, y, x + cw, y + ch))
    # Network coordinates index pixel centers starting at 0. COLMAP starts at 0.5.
    transform = np.array([[w/sw, 0, (x + .5)*w/sw],
                          [0, h/sh, (y + .5)*h/sh], [0, 0, 1]])
    return dict(img=ImgNorm(crop)[None], true_shape=np.int32([[ch, cw]]),
                idx=idx, instance=str(idx)), transform


def epipolar_inliers(a, b):
    """Boolean mask of matches supporting one fundamental matrix, or None.

    OpenCV's USAC can abort with "!model.empty()" on perfectly good matches,
    depending on the order it samples them. Reordering gives an equivalent result.
    """
    rng = np.random.default_rng(42)
    order = np.arange(len(a))
    for method in [cv2.USAC_MAGSAC] * 10 + [cv2.FM_RANSAC]:
        try:
            _, keep = cv2.findFundamentalMat(a[order], b[order], method, 1.5, 0.999, 5000)
        except cv2.error as error:
            print(f"Retrying epipolar check of {len(a)} matches: {error}")
            order = rng.permutation(len(a))
            continue
        if keep is None:
            return None
        mask = np.zeros(len(a), dtype=bool)
        mask[order] = keep.ravel().astype(bool)
        return mask
    return None


def verified_matches(cache, transforms, i, j):
    """Reject weak edges before constructing the component graph or pose tree."""
    import torch

    _, (a, b, conf) = torch.load(cache, map_location="cpu", weights_only=True)
    mask = conf >= 1.5
    a, b, conf = a[mask], b[mask], conf[mask]
    if len(conf) < 32 or float(conf.max()) < 4:
        return None
    valid = epipolar_inliers(a.numpy().astype(np.float32), b.numpy().astype(np.float32))
    if valid is None or valid.sum() < max(32, .20 * len(conf)):
        return None
    a, b, conf = a[valid], b[valid], conf[valid]
    if (conf >= 3).sum() < 12:
        return None
    # Keep only verified observations for the subsequent cached global alignment.
    torch.save(((float(conf.mean()), float(conf.sum()), len(conf)), (a, b, conf)), cache)

    def lift(xy, t):
        return xy.numpy() @ t[:2, :2].T + t[:2, 2]

    return np.column_stack((lift(a, transforms[i]), lift(b, transforms[j])))


def components(edges):
    neighbors = {}
    for i, j in edges:
        neighbors.setdefault(i, set()).add(j)
        neighbors.setdefault(j, set()).add(i)
    groups = []
    while neighbors:
        pending, group = {min(neighbors)}, set()
        while pending:
            i = pending.pop()
            group.add(i)
            pending.update(neighbors.pop(i) - group)
        groups.append(sorted(group))
    return sorted(groups, key=len, reverse=True)


def _predict(images, transforms, edges, cache, device, progress, step, revisit=False):
    from mast3r.model import AsymmetricMASt3R
    from mast3r.cloud_opt.sparse_ga import forward_mast3r

    progress(.05, f"Loading MASt3R 512 on {device.upper()}")
    model = AsymmetricMASt3R.from_pretrained(str(CHECKPOINT)).eval().to(device)

    def match(edges, start, end, label):
        found = {}
        for n, (i, j) in enumerate(edges):
            progress(start + (end-start)*n/len(edges),
                     f"Matching {label} {n+1} of {len(edges)} on {device.upper()}")
            pair = [(images[i], images[j])]
            result, _ = forward_mast3r(pair, model, cache, device=device, subsample=step)
            path = result[str(i), str(j)][1]
            xy = verified_matches(path, transforms, i, j)
            if xy is not None:
                found[i, j] = xy
        return found

    if not revisit:
        return match(edges, .08, .60, "pair")
    matches = match(edges, .08, .32, "pair")
    return _add_revisits(matches, match, images, model, cache, device, progress)


def _add_revisits(matches, match, images, model, cache, device, progress):
    """Link distant photos of the same place when a neighboring view confirms the pose."""
    import revisits

    scores = revisits.similarity(images, model, device, lambda f: progress(
        .32 + .04*f, f"Searching for revisited places on {device.upper()}"))
    if device == "cuda":
        _release()
    found = match(revisits.candidates(scores), .36, .57, "revisit")
    pose = revisits.pose_reader(cache)
    good, unsure = revisits.select(matches, found, pose)
    group = {i: n for n, part in enumerate(components([*matches, *good])) for i in part}
    # A lone link between two groups decides the whole layout, so look for more evidence.
    extra = {pair for i, j in unsure if group.get(i, -1-i) != group.get(j, -1-j)
             for pair in revisits.witnesses((i, j), len(images))} - found.keys()
    if extra:
        found.update(match(sorted(extra), .57, .60, "confirmation"))
        good, _ = revisits.select(matches, found, pose)
    print(f"Revisits: {len(found)} matched, {len(good)} confirmed")
    return {**matches, **{edge: found[edge] for edge in good}}


def _release():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _with_fallback(fn, device, progress, start):
    import torch
    try:
        return fn(device)
    except torch.cuda.OutOfMemoryError:
        if device != "cuda":
            raise
    # Leave the exception scope so the traceback cannot retain the model.
    _release()
    progress(start, "GPU memory exhausted. Retrying on CPU at 512 pixels")
    return fn("cpu")


@contextmanager
def _lean_alignment():
    """Free per-view maps that SparseGA keeps on the GPU but never reads while optimizing.

    With matching_conf_thr=0 every verified edge uses its matches, so the DUSt3R
    regression fallback and its predictions are unused. Results are unchanged.
    """
    from mast3r.cloud_opt import sparse_ga
    original = sparse_ga.condense_data

    def condense(imgs, pairs, views, predictions, dtype):
        predictions.clear()
        sizes, centers, focals, depth, *rest = original(imgs, pairs, views, predictions, dtype)
        # The anchor depths are strided views that would retain each full point map.
        depth = [d.clone() for d in depth]
        views.clear()
        return sizes, centers, focals, depth, *rest

    sparse_ga.condense_data = condense
    try:
        yield
    finally:
        sparse_ga.condense_data = original


def _dense(scene, step, report):
    """Extract confident dense points while holding one full point map on the device.

    Same geometry and occlusion filter as SparseGA.get_dense_pts3d, whose point maps
    for every view would not fit in GPU memory for long sequences.
    """
    import torch
    from dust3r.utils.geometry import geotrf, inv
    from mast3r.cloud_opt.sparse_ga import anchor_depth_offsets, make_pts3d

    K, cam2w = scene.intrinsics, scene.cam2w
    device, n = cam2w.device, len(scene.imgs)
    clouds, depths, confs = [], [], []
    for i, path in enumerate(scene.canonical_paths):
        (_, canon, conf), focal = torch.load(path, map_location=device, weights_only=True)
        h, w = conf.shape
        pixels = torch.from_numpy(np.mgrid[:w, :h].T.reshape(-1, 2)).float().to(device)
        idxs, offsets = anchor_depth_offsets(canon, {0: (pixels, None)}, subsample=step)
        cloud, depth = make_pts3d({0: (pixels, idxs[0], offsets[0])}, K[i:i+1], cam2w[i:i+1],
                                  [scene.depthmaps[i].ravel()], base_focals=[focal], ret_depth=True)
        clouds.append(cloud[0].cpu())
        depths.append(depth[0].view(h, w))
        confs.append(conf)

    world2cam = inv(cam2w)
    xyz, rgb, view = [], [], []
    for i in range(n):
        report(i / n)
        # Views only occlude less confident points, so those below the output
        # threshold can neither survive nor reject a point that would.
        kept = (confs[i].ravel() > 2).nonzero()[:, 0]
        points, conf = clouds[i].to(device)[kept], confs[i].ravel()[kept]
        bad = torch.zeros(len(kept), dtype=torch.bool, device=device)
        for j in range(n):
            if i == j:
                continue
            h, w = confs[j].shape
            proj = geotrf(world2cam[j], points)
            u, v = geotrf(K[j], proj, norm=1, ncol=2).round().long().unbind(-1)
            seen = ((proj[:, 2] > 0) & (0 <= u) & (u < w) & (0 <= v) & (v < h)).nonzero()[:, 0]
            at = v[seen], u[seen]
            bad[seen] |= (proj[seen, 2] < (1 - .001) * depths[j][at]) & (conf[seen] < confs[j][at])
        # Later views compare against confidences already cleaned here.
        confs[i].view(-1)[kept[bad]] = 0
        mask = (confs[i].ravel() > 2) & (depths[i].ravel() > 0)
        mask = mask.cpu() & torch.isfinite(clouds[i]).all(-1)
        xyz.append(clouds[i][mask].numpy())
        rgb.append(np.rint(scene.imgs[i].reshape(-1, 3)[mask.numpy()] * 255).astype(np.uint8))
        view.append(np.full(len(xyz[-1]), i, dtype=np.int32))
        clouds[i] = None
    return np.concatenate(xyz), np.concatenate(rgb), np.concatenate(view)


def _align(indices, images, transforms, matches, cache, shared, device, report, step):
    import torch
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment, cosine_schedule

    local = {idx: n for n, idx in enumerate(indices)}
    views = {i: dict(images[i], idx=local[i]) for i in indices}
    pairs = [(views[i], views[j]) for i, j in matches if i in local and j in local]
    # SparseGA looks up both directions. Its cache swaps the saved matches
    # for the reverse edge, without another network evaluation.
    pairs += [(b, a) for a, b in pairs]
    local_matches = {(local[i], local[j]): xy for (i, j), xy in matches.items()
                     if i in local and j in local}

    def schedule(alpha, lr, end):
        phase = int(lr == .01)
        if round(alpha * 300) % 15 == 0:
            report(.45 * (phase + alpha), f"{'Refining' if phase else 'Aligning'} cameras "
                   f"on {device.upper()} · {round(alpha*100)}%")
        return cosine_schedule(alpha, lr, end)

    report(0., f"Preparing depth maps on {device.upper()}")
    with _lean_alignment():
        scene = sparse_global_alignment(
            list(map(str, indices)), pairs, cache, model=None, device=device, subsample=step,
            shared_intrinsics=shared, kinematic_mode="mst", matching_conf_thr=0.,
            lr1=.07, lr2=.01, niter1=300, niter2=300, schedule=schedule,
        )
    report(.91, "Building the dense point cloud")
    with torch.no_grad():
        xyz, rgb, view = _dense(scene, step, lambda f: report(.91 + .09*f, "Building the dense point cloud"))
        poses = scene.cam2w.detach().cpu().double().numpy()
        K = np.stack([transforms[i] for i in indices]) @ scene.intrinsics.detach().cpu().numpy()
    if not (np.isfinite(poses).all() and np.isfinite(K).all()):
        raise ValueError("Camera alignment failed. Try images with more overlap and parallax.")
    return dict(indices=indices, c2w=poses, K=K, matches=local_matches,
                dense_xyz=xyz, dense_rgb=rgb, dense_view=view,
                versions={"model": MODEL, "mast3r": REVISION, "torch": str(torch.__version__),
                          "opencv": cv2.__version__, "dust3r": "3cc8c88c413bb9e34c41db0e0eef99c2ee010b12"})


def reconstruct(paths, work, settings, progress):
    progress(.01, "Preparing MASt3R")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("MASt3R checkpoint missing. Run setup.ps1 first.")
    src = str(ROOT / "vendor" / "mast3r")
    if src not in sys.path:
        sys.path.insert(0, src)
    import torch
    import mast3r.utils.path_to_dust3r  # registers bundled DUSt3R
    from colmap_export import camera_groups

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = "cuda" if settings.get("device") != "cpu" and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    work.mkdir(parents=True, exist_ok=True)
    cache = str(work.resolve())
    # Matching, depth anchors and dense extraction must use the same grid.
    step = GRID_STEP[settings.get("quality", "standard")]
    images, transforms = zip(*(prepare(p, i) for i, p in enumerate(paths)))
    groups = camera_groups(paths, settings.get("shared_intrinsics", True))
    edges = [(i, j) for i, j in itertools.combinations(range(len(paths)), 2)
             if settings.get("graph", "complete") == "complete" or j - i <= 2]
    revisit = settings.get("graph") == "revisits"
    try:
        matches = _with_fallback(
            lambda d: _predict(images, transforms, edges, cache, d, progress, step, revisit), device, progress, .05)
        progress(.60, "Releasing model memory")
        _release()
        parts = components(matches)
        if not parts:
            raise ValueError("No verified matches. Use overlapping, textured photos from different positions.")
        results = []
        for n, indices in enumerate(parts):
            def report(frac, msg):
                progress(.61 + .38 * (n + frac) / len(parts), f"Group {n+1}/{len(parts)} · {msg}")

            shared = len({groups[i] for i in indices}) == 1
            results.append(_with_fallback(
                lambda d: _align(indices, images, transforms, matches, cache, shared, d, report, step),
                device, progress, .61 + .38 * n/len(parts)))
            _release()
        progress(1., "Alignment complete")
        return results
    finally:
        if device == "cuda":
            print(f"Peak PyTorch reserved memory {torch.cuda.max_memory_reserved()/2**20:.0f} MiB")
        _release()
