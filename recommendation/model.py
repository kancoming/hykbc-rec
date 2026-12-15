"""HyKBC-Rec recommendation model and BPR loss (Section 3.5 & Section 4.3.3)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadHistoryAttention(nn.Module):
    """Multi-head bilinear attention over a user's historical recipe embeddings."""

    def __init__(self, dim: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        if dim <= 0 or num_heads <= 0:
            raise ValueError("dim and num_heads must be positive")
        self.dim = dim
        self.num_heads = num_heads
        self.attention_matrices = nn.Parameter(torch.empty(num_heads, dim, dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for matrix in self.attention_matrices:
            nn.init.xavier_uniform_(matrix)

    def forward(
        self,
        user_embeddings: torch.Tensor,
        history_embeddings: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = history_mask.to(dtype=torch.bool, device=history_embeddings.device)
        if not torch.all(mask.any(dim=-1)):
            raise ValueError("Every user must have at least one training-history item")

        logits = torch.einsum(
            "bd,hde,ble->bhl",
            user_embeddings,
            self.attention_matrices,
            history_embeddings,
        )
        logits = logits.masked_fill(~mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(logits, dim=-1).masked_fill(~mask.unsqueeze(1), 0.0)
        head_outputs = torch.einsum("bhl,bld->bhd", weights, history_embeddings)
        return head_outputs.mean(dim=1), weights


class HyKBCRec(nn.Module):
    """Knowledge-Behavior Collaborative Recommendation model (Section 3.5).

    Supports the three user-history aggregation strategies evaluated in Table 10:
      - ``attention``: multi-head bilinear attention (default, H=4)
      - ``mean``: uniform mean pooling over training history
      - ``simple_weighted_sum``: scaled dot-product softmax weighted sum
    """

    SUPPORTED_AGGREGATORS = frozenset({"attention", "mean", "simple_weighted_sum"})

    def __init__(
        self,
        num_users: int,
        recipe_embeddings: torch.Tensor,
        dim: int = 32,
        num_heads: int = 4,
        aggregator: str = "attention",
        freeze_recipe_embeddings: bool = True,
    ) -> None:
        super().__init__()
        if aggregator not in self.SUPPORTED_AGGREGATORS:
            raise ValueError(
                f"aggregator must be one of {sorted(self.SUPPORTED_AGGREGATORS)}"
            )
        if recipe_embeddings.ndim != 2 or recipe_embeddings.shape[1] != dim:
            raise ValueError(f"recipe_embeddings must have shape [num_recipes, {dim}]")

        self.dim = dim
        self.num_heads = num_heads
        self.aggregator = aggregator
        self.user_embeddings = nn.Embedding(num_users, dim)
        self.recipe_embeddings = nn.Embedding.from_pretrained(
            recipe_embeddings.detach().clone().to(dtype=torch.float32),
            freeze=freeze_recipe_embeddings,
        )
        self.history_attention = (
            MultiHeadHistoryAttention(dim, num_heads)
            if aggregator == "attention"
            else None
        )
        self.fusion = nn.Linear(2 * dim, dim)

    def aggregate_history(
        self,
        user_vectors: torch.Tensor,
        history_ids: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mask = history_mask.to(dtype=torch.bool, device=history_ids.device)
        if not torch.all(mask.any(dim=-1)):
            raise ValueError("Every user must have at least one training-history item")

        history_vectors = self.recipe_embeddings(history_ids)
        if self.aggregator == "attention":
            return self.history_attention(user_vectors, history_vectors, mask)

        if self.aggregator == "simple_weighted_sum":
            logits = torch.einsum("bd,bld->bl", user_vectors, history_vectors)
            logits = logits / (float(self.dim) ** 0.5)
            logits = logits.masked_fill(~mask, float("-inf"))
            weights = torch.softmax(logits, dim=-1).masked_fill(~mask, 0.0)
            aggregate = torch.einsum("bl,bld->bd", weights, history_vectors)
            return aggregate, weights

        float_mask = mask.unsqueeze(-1).to(dtype=history_vectors.dtype)
        aggregate = (history_vectors * float_mask).sum(dim=1) / float_mask.sum(dim=1)
        return aggregate, None

    def encode_users(
        self,
        user_ids: torch.Tensor,
        history_ids: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        user_vectors = self.user_embeddings(user_ids)
        history_vectors, weights = self.aggregate_history(
            user_vectors, history_ids, history_mask
        )
        final_users = F.relu(
            self.fusion(torch.cat([user_vectors, history_vectors], dim=-1))
        )
        return final_users, weights

    def forward(
        self,
        user_ids: torch.Tensor,
        history_ids: torch.Tensor,
        history_mask: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        final_users, weights = self.encode_users(user_ids, history_ids, history_mask)
        candidates = self.recipe_embeddings(candidate_ids)
        return (final_users * candidates).sum(dim=-1), weights

    def score_all(
        self,
        user_ids: torch.Tensor,
        history_ids: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        final_users, _ = self.encode_users(user_ids, history_ids, history_mask)
        return final_users @ self.recipe_embeddings.weight.transpose(0, 1)


class BPRLoss(nn.Module):
    """Bayesian Personalized Ranking loss with squared L2 regularization."""

    def __init__(self, l2_weight: float = 1e-7) -> None:
        super().__init__()
        if l2_weight < 0:
            raise ValueError("l2_weight must be non-negative")
        self.l2_weight = l2_weight

    def forward(
        self,
        positive_scores: torch.Tensor,
        negative_scores: torch.Tensor,
        parameters=(),
    ) -> torch.Tensor:
        ranking = F.softplus(-(positive_scores - negative_scores)).mean()
        if self.l2_weight == 0:
            return ranking
        reg = ranking.new_zeros(())
        for param in parameters:
            if param.requires_grad:
                reg = reg + param.square().sum()
        return ranking + self.l2_weight * reg
