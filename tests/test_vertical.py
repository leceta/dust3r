import numpy as np
from vertical import _vertical, photo_up


def test_portrait_line_consensus_with_tilt_and_outliers():
    prior = photo_up(6)
    np.testing.assert_array_equal(prior, [-1., 0., 0.])
    expected = np.array([-.94, .02, .34])
    expected /= np.linalg.norm(expected)
    rng = np.random.default_rng(7)
    normals = rng.normal(size=(100, 3))
    normals[:70] = np.cross(normals[:70], expected)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    np.testing.assert_allclose(_vertical(normals, np.ones(100), prior), expected, atol=.005)
    assert _vertical(np.tile([0., 1., 0.], (12, 1)), np.ones(12), prior) is None
