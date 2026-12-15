"""TransE with squared Euclidean distance."""

import torch

from models.base import KGModel


class TransE(KGModel):
    def __init__(self, args):
        super().__init__(args)
        self.entity = self.table(self.sizes[0], self.rank)
        self.rel = self.table(self.sizes[1], self.rank)

    def get_queries(self, queries):
        h, r, _ = queries.unbind(1)
        return self.entity(h) + self.rel(r), self.bh(h)

    def similarity_score(self, query, tails, eval_mode):
        if eval_mode:
            return -torch.cdist(
                query, tails, compute_mode="donot_use_mm_for_euclid_dist"
            ).square()
        return -(query - tails).square().sum(1, keepdim=True)
