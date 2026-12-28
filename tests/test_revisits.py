import numpy as np
from scipy.spatial.transform import Rotation

import engine
import revisits


def test_candidates_skip_neighbors_and_repeated_places():
    scores = np.zeros((12, 12))
    for (i, j), v in {(0, 1): 9, (0, 8): 5, (0, 9): 4, (0, 5): 3, (0, 3): 1}.items():
        scores[i, j] = scores[j, i] = v
    found = revisits.candidates(scores)
    assert found[0] == (0, 8)
    assert (0, 5) in found and (0, 1) not in found and (0, 3) in found
    assert all(j - i > revisits.NEIGHBORS for i, j in found)


def test_robust_similarity():
    rng = np.random.default_rng(1)
    source = rng.uniform([-2, -2, 4], [2, 2, 8], (600, 3))
    rotation = Rotation.from_euler("xyz", [5, 30, -10], degrees=True).as_matrix()
    target = 1.3 * source @ rotation.T + [1, 0, .5]
    target[:60] += rng.normal(0, 2, (60, 3))
    s, r, t, _ = revisits.fit_similarity(source, target, rng.uniform(1, 2, 600))
    np.testing.assert_allclose(r, rotation, atol=.01)
    np.testing.assert_allclose([s, *t], [1.3, 1, 0, .5], atol=.05)


def _poses(count, wrong=()):
    centers = np.column_stack((np.arange(count) * .5, np.zeros((count, 2))))
    def pose(i, j):
        shift = centers[j] - centers[i] + ([3., 0, 0] if (i, j) in wrong else 0)
        return 1., np.eye(3), shift, 5.
    return pose


def test_lookalike_links_are_rejected():
    sequential = [(0, 1), (1, 2), (8, 9)]
    good, unsure = revisits.select(sequential, [(1, 8), (1, 9), (0, 9)], _poses(10, {(0, 9)}))
    assert good == [(1, 8), (1, 9)] and unsure == [(0, 9)]


def test_lone_bridge_needs_confirmation(monkeypatch):
    monkeypatch.setattr(revisits, "similarity", lambda *_: None)
    monkeypatch.setattr(revisits, "candidates", lambda _: [(1, 8)])
    sequential = {(0, 1): "s", (8, 9): "s"}
    for wrong, available in ((set(), True), ({(1, 8)}, True), (set(), False)):
        monkeypatch.setattr(revisits, "pose_reader", lambda _: _poses(10, wrong))
        calls = []
        def match(edges, start, end, label):
            calls.append(label)
            return {e: label for e in edges if e in {(1, 8), (1, 9)} and (available or e == (1, 8))}
        result = engine._add_revisits(sequential, match, [None]*10, None, "", "cpu", lambda *_: None)
        assert calls == ["revisit", "confirmation"]
        assert ((1, 8) in result) == (available and not wrong)
        assert sequential.items() <= result.items()
