"""Entity scoring and filtered evaluation in both link directions."""

import torch
from torch import nn


class KGModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.sizes = args.sizes
        self.rank = args.rank
        self.data_type = torch.float64 if args.dtype == "double" else torch.float32
        self.bias = args.bias
        self.init_size = args.init_size
        self.register_buffer("gamma", torch.tensor([float(args.gamma)]))
        self.bh = self.table(self.sizes[0], 1, zero=True)
        self.bt = self.table(self.sizes[0], 1, zero=True)
        for bias in (self.bh, self.bt):
            bias.requires_grad_(self.bias == "learn")

    def table(self, rows, width, zero=False):
        layer = nn.Embedding(rows, width, dtype=self.data_type)
        if zero:
            nn.init.zeros_(layer.weight)
        else:
            nn.init.normal_(layer.weight, std=self.init_size)
        return layer

    def get_rhs(self, queries, eval_mode):
        if eval_mode:
            return self.entity.weight, self.bt.weight
        tails = queries[:, 2]
        return self.entity(tails), self.bt(tails)

    def get_factors(self, queries):
        h, r, t = queries.unbind(1)
        return self.entity(h), self.rel(r), self.entity(t)

    def score(self, lhs, rhs, eval_mode):
        query, head_bias = lhs
        vectors, tail_bias = rhs
        result = self.similarity_score(query, vectors, eval_mode)
        if self.bias == "learn":
            result = result + (head_bias + (tail_bias.T if eval_mode else tail_bias))
        elif self.bias == "constant":
            result = result + self.gamma
        return result

    def forward(self, queries, eval_mode=False, *, with_factors=True):
        scores = self.score(
            self.get_queries(queries), self.get_rhs(queries, eval_mode), eval_mode
        )
        return scores, self.get_factors(queries) if with_factors else ()

    @torch.no_grad()
    def get_ranking(self, queries, filters, batch_size=1000):
        """Assign the last tied rank after removing other known positives."""
        if not len(queries) or batch_size < 1:
            raise ValueError("Ranking needs queries and a positive batch size")
        ranks = []
        for batch in queries.split(batch_size):
            scores, _ = self(batch, eval_mode=True, with_factors=False)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Non-finite link prediction scores")
            targets = scores.gather(1, batch[:, 2:3])
            scores.scatter_(1, batch[:, 2:3], -torch.inf)
            for row, (head, relation, _) in enumerate(batch.tolist()):
                skip = filters.get((head, relation), ())
                if len(skip):
                    scores[row, list(skip)] = -torch.inf
            ranks.append(1 + (scores >= targets).sum(1))
        return torch.cat(ranks).float().cpu()

    def compute_metrics(self, examples, filters, batch_size=500):
        inverse = examples[:, [2, 1, 0]]
        inverse[:, 1] += self.sizes[1] // 2
        mr, mrr, hits = {}, {}, {}
        for side, triples in (("rhs", examples), ("lhs", inverse)):
            rank = self.get_ranking(triples, filters[side], batch_size)
            mr[side] = rank.mean().item()
            mrr[side] = rank.reciprocal().mean().item()
            hits[side] = (rank[:, None] <= torch.tensor([1, 3, 10])).float().mean(0)
        return mr, mrr, hits
