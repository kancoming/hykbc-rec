"""Complex bilinear scoring with optional unit-modulus relations."""

import torch
from torch import nn

from models.base import KGModel


def _complex(vectors):
    return torch.complex(*vectors.chunk(2, dim=-1))


class ComplEx(KGModel):
    def __init__(self, args):
        super().__init__(args)
        if self.rank % 2:
            raise ValueError("Complex scoring requires an even rank")
        self.embeddings = nn.ModuleList(
            self.table(n, self.rank) for n in self.sizes[:2]
        )
        self.rank //= 2

    @property
    def entity(self):
        return self.embeddings[0]

    @property
    def rel(self):
        return self.embeddings[1]

    def relation(self, ids):
        return _complex(self.rel(ids))

    def get_queries(self, queries):
        h, r, _ = queries.unbind(1)
        product = _complex(self.entity(h)) * self.relation(r)
        return torch.cat((product.real, product.imag), dim=1), self.bh(h)

    def similarity_score(self, query, tails, eval_mode):
        return query @ tails.T if eval_mode else (query * tails).sum(1, keepdim=True)

    def get_factors(self, queries):
        return tuple(_complex(t).abs() for t in super().get_factors(queries))


class RotatE(ComplEx):
    """Unit complex rotation with inner-product scoring and entity biases."""

    def relation(self, ids):
        z = super().relation(ids)
        mag = z.abs()
        return torch.where(mag < 1e-15, torch.ones_like(z), z / mag.clamp_min(1e-15))
