"""Poincare ball operators for positive curvature magnitudes."""

import torch
from torch.utils.checkpoint import checkpoint

MIN_NORM = 1e-15
BALL_EPS = {torch.float32: 4e-3, torch.float64: 1e-5}


def project(x, c):
    radius = (1 - BALL_EPS[x.dtype]) / c.sqrt()
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(length > radius, x / length.clamp_min(MIN_NORM) * radius, x)


def expmap0(u, c):
    # tanh(z)/z tends to 1 at zero, so the derivative there is the identity.
    z = c.sqrt() * torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    z = z.clamp_min(MIN_NORM)
    return project(torch.tanh(z.clamp_max(15)) * u / z, c)


def mobius_add(x, y, c):
    a = c * x.square().sum(-1, keepdim=True)
    b = c * y.square().sum(-1, keepdim=True)
    cross = 2 * c * (x * y).sum(-1, keepdim=True)
    return ((1 + cross + b) * x + (1 - a) * y) / (1 + cross + a * b).clamp_min(MIN_NORM)


def _distance(x, y, c):
    def margin(point):
        return (1 - c * point.square().sum(-1, keepdim=True)).clamp_min(MIN_NORM)

    # Coordinate differences retain small separations near the ball boundary.
    delta = 2 * c * (x - y).square().sum(-1, keepdim=True) / (margin(x) * margin(y))
    delta = delta + MIN_NORM**2
    return torch.log1p(delta + (delta * (delta + 2)).sqrt()) / c.sqrt()


def _all_pairs(x, candidates, c, tangent):
    # A shared curvature needs only one projection per entity.
    c = c.reshape(-1, 1, 1)
    if tangent and len(c) == 1:
        candidates = expmap0(candidates, c[0])
        tangent = False

    def block(queries, tails, curvature):
        points = expmap0(tails, curvature) if tangent else tails
        return _distance(queries[:, None, :], points, curvature).squeeze(-1)

    # Bound temporary coordinate tensors and recompute them in backward.
    width = max(1, 2**20 // max(x.numel(), 1))
    chunks = []
    for tails in candidates.split(width):
        if torch.is_grad_enabled() and any(t.requires_grad for t in (x, tails, c)):
            scores = checkpoint(block, x, tails, c, use_reentrant=False)
        else:
            scores = block(x, tails, c)
        chunks.append(scores)
    return torch.cat(chunks, dim=1)


def hyp_distance(x, y, c, eval_mode=False):
    """Distances to points on the ball, paired or for the full catalog."""
    return _all_pairs(x, y, c, False) if eval_mode else _distance(x, y, c)


def hyp_distance_multi_c(x, v, c, eval_mode=False):
    """Distances to tangent vectors under shared or per-query curvature."""
    if eval_mode:
        return _all_pairs(x, v, c, True)
    return _distance(x, expmap0(v, c), c)
