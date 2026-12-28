"""Find photos that revisit the same place, and keep only links their neighbors confirm."""
from functools import lru_cache

import numpy as np

NEIGHBORS = 2       # Sequential matching already covers this distance in the list.
PER_PHOTO = 2       # Candidate revisits searched for each photo.
MAX_ANGLE = 8.      # Triangle closure limits, in degrees and fractions of scene depth.
MAX_SHIFT = .12


def similarity(images, model, device, report):
    """Score every photo pair by mutual nearest encoder tokens, without decoding pairs."""
    import torch

    tokens = []
    with torch.no_grad():
        for n, view in enumerate(images):
            report(n / len(images))
            shape = torch.from_numpy(view["true_shape"])
            tokens.append(model._encode_image(view["img"].to(device), shape)[0][0].float().cpu())
        # Whitening suppresses directions common to all photos, such as sky or walls.
        sample = torch.cat([t[::4] for t in tokens]).to(device)
        mean = sample.mean(0)
        values, vectors = torch.linalg.eigh(torch.cov((sample - mean).T))
        project = vectors[:, -256:] / values[-256:].clip(min=1e-6).sqrt()
        tokens = [torch.nn.functional.normalize((t.to(device) - mean) @ project, dim=1) for t in tokens]
        scores = np.zeros((len(tokens), len(tokens)))
        for i, a in enumerate(tokens):
            row = []
            for b in tokens[i+1:]:
                s = a @ b.T
                best, at = s.max(1)
                mutual = s.argmax(0)[at] == torch.arange(len(a), device=device)
                row.append((mutual * best.clip(min=0)**2).sum() / max(len(a), len(b)))
            if row:
                scores[i, i+1:] = torch.stack(row).cpu().numpy()
    return scores + scores.T


def candidates(scores):
    """Best distinct places per photo, strongest first, excluding sequential neighbors."""
    found = set()
    for i, row in enumerate(scores):
        row = row.copy()
        row[max(0, i-NEIGHBORS):i+NEIGHBORS+1] = 0
        for _ in range(PER_PHOTO):
            j = int(row.argmax())
            if row[j] <= 0:
                break
            found.add((min(i, j), max(i, j)))
            row[max(0, j-NEIGHBORS):j+NEIGHBORS+1] = 0
    return sorted(found, key=lambda e: (-scores[e], e))


def fit_similarity(source, target, weights):
    """Robust s, R, t with target = s R source + t, plus the median target depth."""
    keep = weights > np.median(weights)
    source, target, weights = source[keep], target[keep], weights[keep]
    for _ in range(4):
        w = weights / weights.sum()
        a, b = w @ source, w @ target
        u, d, vt = np.linalg.svd(((target - b) * w[:, None]).T @ (source - a))
        sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
        rotation = u * sign @ vt
        scale = (d * sign).sum() / (w @ ((source - a)**2).sum(axis=1))
        shift = b - scale * rotation @ a
        error = np.linalg.norm(target - scale * source @ rotation.T - shift, axis=1)
        weights = weights / (1 + (error / np.linalg.norm(target, axis=1) / .05)**2)
    return scale, rotation, shift, float(np.median(target[:, 2]))


def pose_reader(cache):
    """Relative pose of each matched pair, from the predictions already on disk."""
    import torch
    from mast3r.utils.misc import hash_md5

    @lru_cache(maxsize=None)
    def pose(i, j):
        def load(a, b):
            path = f"{cache}/forward/{hash_md5(str(a))}/{hash_md5(str(b))}.pth"
            return torch.load(path, map_location="cpu", weights_only=True)

        def thin(t, width):
            return t.reshape(-1, width)[::37].double().numpy()

        # Photo j as seen in its own frame and in the frame of photo i.
        own, conf = load(j, i)[:2]
        seen, seen_conf = load(i, j)[2:]
        weights = np.minimum(thin(conf, 1), thin(seen_conf, 1))[:, 0]
        return fit_similarity(thin(own, 3), thin(seen, 3), weights)
    return pose


def confirmed(edge, linked, pose):
    """Whether any third photo agrees on where the two cameras stand."""
    def directed(i, j):
        if i < j:
            return pose(i, j)[:3]
        s, r, t = pose(j, i)[:3]
        return 1 / s, r.T, -r.T @ t / s

    i, j = edge
    _, rotation, shift, depth = pose(i, j)
    for k in linked.get(i, set()) & linked.get(j, set()):
        s, ra, ta = directed(i, k)
        _, rb, tb = directed(k, j)
        cos = (np.trace(ra @ rb @ rotation.T) - 1) / 2
        angle = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
        if angle < MAX_ANGLE and np.linalg.norm(s * ra @ tb + ta - shift) < MAX_SHIFT * depth:
            return True
    return False


def adjacency(edges):
    linked = {}
    for i, j in edges:
        linked.setdefault(i, set()).add(j)
        linked.setdefault(j, set()).add(i)
    return linked


def select(sequential, links, pose):
    """Split revisit links into confirmed and unconfirmed ones."""
    linked = adjacency([*sequential, *links])
    good = [e for e in links if confirmed(e, linked, pose)]
    return good, [e for e in links if e not in set(good)]


def witnesses(edge, count):
    """Nearby pairs that would complete a triangle with an unconfirmed link."""
    i, j = edge
    pairs = [(i, j-1), (i, j+1), (i-1, j), (i+1, j)]
    return [(a, b) for a, b in pairs if 0 <= a < b < count and b - a > NEIGHBORS]
