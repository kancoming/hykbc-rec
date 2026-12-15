"""Mini-batch KGE training with sampled logistic or full softmax loss."""

import torch
from torch.nn import functional as F


class KGOptimizer:
    def __init__(
        self,
        model,
        regularizer,
        optimizer,
        batch_size,
        neg_sample_size,
        double_neg=False,
        verbose=False,
    ):
        if batch_size < 1 or neg_sample_size < 0:
            raise ValueError("Invalid batch or negative sample count")
        self.model = model
        self.optimizer = optimizer
        self.regularizer = regularizer
        self.batch_size = batch_size
        self.neg_sample_size = neg_sample_size
        self.double_neg = double_neg

    def calculate_loss(self, input_batch):
        regularize = self.regularizer is not None and self.regularizer.weight != 0
        logits, factors = self.model(
            input_batch, eval_mode=self.neg_sample_size == 0, with_factors=regularize
        )
        if self.neg_sample_size:
            negatives = input_batch.repeat(self.neg_sample_size, 1)
            negatives[:, 2].random_(self.model.sizes[0])
            if self.double_neg:
                negatives[:, 0].random_(self.model.sizes[0])
            other, _ = self.model(negatives, with_factors=False)
            loss = F.softplus(torch.cat((-logits, other))).mean()
        else:
            loss = F.cross_entropy(logits, input_batch[:, 2])
        if regularize:
            loss = loss + self.regularizer(factors)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite KGE training loss")
        return loss

    def epoch(self, examples):
        order = torch.randperm(len(examples), device=examples.device)
        total = 0.0
        for indices in order.split(self.batch_size):
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.calculate_loss(examples[indices])
            loss.backward()
            self.optimizer.step()
            total += loss.item() * len(indices)
        return total / len(examples)
