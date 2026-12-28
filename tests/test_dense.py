import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation

import dense


def _scene(count=5, size=(1024, 768), f=900.):
    """A wall at y=0 seen by refined cameras, and a bent initial estimate of them."""
    rng = np.random.default_rng(5)
    w, h = size
    model = pc.Reconstruction()
    model.add_camera_with_trivial_rig(pc.Camera(camera_id=1, model="SIMPLE_RADIAL", width=w, height=h,
                                                params=[f, w/2, h/2, .02]))
    down = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])
    camera = model.cameras[1]
    clouds, views, initial, truth = [], [], [], []
    for n in range(count):
        rotation = Rotation.from_euler("z", 4*n - 8, degrees=True).as_matrix() @ down
        center = np.array([n * 1., -8., 0])
        def wall(pixels):
            rays = np.column_stack((camera.cam_from_img(pixels), np.ones(len(pixels)))) @ rotation.T
            return -center[1] / rays[:, 1]
        grid = np.mgrid[8:w:16, 8:h:16].reshape(2, -1).T + .5
        depth = wall(grid) * (1 + .15*n)                       # Each photo has its own scale error.
        local = np.column_stack(((grid - [w/2, h/2]) / f, np.ones(len(grid)))) * depth[:, None]
        pose = np.eye(4)                                        # Growing drift before refinement.
        pose[:3, :3] = Rotation.from_euler("z", 3*n, degrees=True).as_matrix() @ rotation
        pose[:3, 3] = center + [0, .3*n, 0]
        initial.append(pose)
        clouds.append(local @ pose[:3, :3].T + pose[:3, 3])
        views.append(np.full(len(grid), n))
        observed = grid[rng.choice(len(grid), 200, replace=False)]
        xyz = np.column_stack((camera.cam_from_img(observed), np.ones(200))) * wall(observed)[:, None]
        xyz = xyz @ rotation.T + center
        image = pc.Image(f"{n}.jpg", observed, 1, n + 1)
        world = np.column_stack((rotation, center))
        model.add_image_with_trivial_frame(image, pc.Rigid3d(world).inverse())
        for k, p in enumerate(xyz):
            track = pc.Track()
            track.add_element(n + 1, k)
            model.add_point3D(p, track)
    cloud = np.concatenate(clouds)
    source = dict(indices=list(range(count)), K=np.stack([K]*count), c2w=np.stack(initial), dense_xyz=cloud,
                  dense_rgb=np.zeros((len(cloud), 3), np.uint8), dense_view=np.concatenate(views))
    return model, [f"{n}.jpg" for n in range(count)], source


def test_wall_stays_flat_after_cameras_are_refined():
    model, names, source = _scene()
    assert abs(source["dense_xyz"][:, 1]).max() > 1             # The initial wall is split.
    xyz, rgb, used = dense.place(model, names, source)
    assert used == 5 and len(xyz) == len(rgb) == len(source["dense_xyz"])
    assert abs(xyz[:, 1]).max() < .03


def test_photo_without_reliable_depth_is_skipped():
    model, names, source = _scene()
    bad = source["dense_view"] == 2
    noise = np.random.default_rng(0).uniform(.3, 3, (bad.sum(), 1))
    center = source["c2w"][2, :3, 3]
    source["dense_xyz"][bad] = center + (source["dense_xyz"][bad] - center) * noise
    xyz, _, used = dense.place(model, names, source)
    assert used == 4 and abs(xyz[:, 1]).max() < .03
