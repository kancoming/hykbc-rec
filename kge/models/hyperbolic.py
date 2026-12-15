"""Quaternion rotation, Mobius translation and optional Householder reflection."""

import torch
from torch import nn
from torch.nn import functional as F

from models.base import KGModel
from utils.hyperbolic import expmap0, hyp_distance_multi_c, mobius_add, project


def quaternion_rotation(relation, entity):
    """Right Hamilton product with identity rotation for degenerate blocks."""
    blocks = relation.reshape(len(relation), 4, -1)
    norm = torch.linalg.vector_norm(blocks, dim=1, keepdim=True)
    identity = relation.new_tensor([1, 0, 0, 0]).view(1, 4, 1)
    unit = torch.where(norm < 1e-15, identity, blocks / norm.clamp_min(1e-15))
    q = entity.reshape_as(blocks)
    a, u = q[:, :1], q[:, 1:]
    b, v = unit[:, :1], unit[:, 1:]
    real = a * b - (u * v).sum(1, keepdim=True)
    imag = a * v + b * u + torch.linalg.cross(u, v, dim=1)
    return torch.cat((real, imag), dim=1).flatten(1)


def householder_reflection(entity, normal, eps=1e-9):
    unit = F.normalize(normal, dim=-1, eps=eps)
    return entity - 2 * (entity * unit).sum(-1, keepdim=True) * unit


class ThreeH_TH(KGModel):
    def __init__(self, args):
        super().__init__(args)
        if self.rank % 4:
            raise ValueError(
                "Quaternion rotation requires a multiple of four dimensions"
            )
        n, relations, _ = self.sizes
        self.entity = self.table(n, self.rank)
        self.rel = self.table(relations, self.rank)
        self.rel_diag = self.table(relations, self.rank)
        nn.init.uniform_(self.rel_diag.weight, -1, 1)
        self.multi_c = args.multi_c
        self.c = nn.Parameter(
            torch.ones(relations if self.multi_c else 1, 1, dtype=self.data_type)
        )

    def get_queries(self, queries):
        h, r, _ = queries.unbind(1)
        curvature = F.softplus(self.c[r] if self.multi_c else self.c)
        point = expmap0(self.entity(h), curvature)
        rotated = quaternion_rotation(self.rel_diag(r), point)
        offset = expmap0(self.rel(r), curvature)
        move = project(mobius_add(rotated, offset, curvature), curvature)
        return (move, curvature), self.bh(h)

    def similarity_score(self, query, tails, eval_mode):
        point, curvature = query
        return -hyp_distance_multi_c(point, tails, curvature, eval_mode).square()


class ThreeH_TH_RH(ThreeH_TH):
    def __init__(self, args):
        super().__init__(args)
        self.ref = self.table(self.sizes[1], self.rank)

    def get_queries(self, queries):
        (point, c), bias = super().get_queries(queries)
        reflected = householder_reflection(point, self.ref(queries[:, 1]))
        return (project(reflected, c), c), bias
