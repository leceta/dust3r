import sys
import numpy as np
from PIL import Image
import pytest

import engine


def test_connected_components_and_isolated_views():
    assert engine.components([(2, 4), (0, 3), (3, 5), (0, 5)]) == [[0, 3, 5], [2, 4]]
    assert engine.components([]) == []


@pytest.mark.parametrize("size,network_size,resized,offset", [
    ((3000, 2000), (512, 336), (512, 341), (0, 2)),
    ((2000, 3000), (336, 512), (341, 512), (2, 0)),
    ((1024, 1024), (512, 384), (512, 512), (0, 64)),
])
def test_original_pixel_transform(size, network_size, resized, offset, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(engine.ROOT / "vendor" / "mast3r" / "dust3r"))
    path = tmp_path / "input.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", size).save(path, exif=exif)
    original = path.read_bytes()
    view, transform = engine.prepare(path, 0)
    assert view["img"].shape[-2:] == network_size[::-1]
    assert original == path.read_bytes()
    for pixel in ((0, 0), (25, 30), (100, 200)):
        expected = (np.array(pixel) + offset + .5) * size / resized
        np.testing.assert_allclose((transform @ [*pixel, 1])[:2], expected)


def test_gpu_oom_retry_after_exception_scope(monkeypatch):
    import torch

    events = []
    def compute(device):
        events.append(device)
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError()
        return 42

    def cleanup():
        assert sys.exc_info()[0] is None
        events.append("released")

    monkeypatch.setattr(engine, "_release", cleanup)
    assert engine._with_fallback(compute, "cuda", lambda *_: None, 0) == 42
    assert events == ["cuda", "released", "cpu"]


def test_streamed_dense_cloud_matches_upstream(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(engine.ROOT / "vendor" / "mast3r"))
    import torch
    from mast3r.cloud_opt.sparse_ga import SparseGA

    gen = torch.Generator().manual_seed(7)
    scene = SparseGA.__new__(SparseGA)
    n, step = 4, 8
    # Mixed orientations, with overlapping views at inconsistent depths.
    shapes = [(48, 64), (64, 48), (48, 64), (48, 64)]
    scene.imgs = [torch.rand(h, w, 3, generator=gen).numpy() for h, w in shapes]
    scene.cam2w = torch.eye(4).repeat(n, 1, 1)
    scene.cam2w[:, 0, 3] = torch.arange(n) * .1
    scene.intrinsics = torch.stack([torch.tensor([[60., 0, w/2], [0, 60, h/2], [0, 0, 1]])
                                    for h, w in shapes])
    scene.depthmaps = [2 + torch.rand(h//step, w//step, generator=gen) for h, w in shapes]
    scene.canonical_paths = []
    for i, (h, w) in enumerate(shapes):
        path = tmp_path / f"{i}.pth"
        conf = 1 + 4 * torch.rand(h, w, generator=gen)
        torch.save(((torch.rand(h, w, 3), 1 + .1*torch.rand(h, w, generator=gen), conf),
                    torch.tensor([60.])), path)
        scene.canonical_paths.append(str(path))

    points, depths, confs = scene.get_dense_pts3d(clean_depth=True, subsample=step)
    masks = [(c.ravel() > 2) & (d.ravel() > 0) for c, d in zip(confs, depths)]
    raw = sum(int((torch.load(p)[0][2] > 2).sum()) for p in scene.canonical_paths)
    expected = torch.cat([p[m] for p, m in zip(points, masks)]).numpy()
    assert 0 < len(expected) < raw  # The occlusion filter is exercised.
    xyz, rgb, view = engine._dense(scene, step, lambda _: None)
    np.testing.assert_array_equal(xyz, expected)
    assert rgb.shape == xyz.shape and rgb.dtype == np.uint8
    np.testing.assert_array_equal(np.bincount(view), [int(m.sum()) for m in masks])


@pytest.mark.parametrize("failures", [0, 2, 10, 11])
def test_epipolar_check_survives_opencv_failures(failures, monkeypatch):
    rng = np.random.default_rng(3)
    xyz = rng.uniform([-1, -1, 3], [1, 1, 6], (200, 3))
    a, b = (((xyz - [x, 0, 0])[:, :2] / xyz[:, 2:] * 400 + 256).astype(np.float32) for x in (0, .5))
    b[:20] += rng.uniform(40, 90, (20, 2)).astype(np.float32)
    solve, calls = engine.cv2.findFundamentalMat, []

    def flaky(*args):
        calls.append(args[2])
        if len(calls) <= failures:
            raise engine.cv2.error("!model.empty()")
        return solve(*args)

    monkeypatch.setattr(engine.cv2, "findFundamentalMat", flaky)
    mask = engine.epipolar_inliers(a, b)
    assert len(calls) == min(failures + 1, 11)
    if failures == 11:
        assert mask is None
    else:
        assert mask[20:].mean() > .95 and mask[:20].mean() < .3
