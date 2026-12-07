"""Shared-transformer dual encoder and WP2 training objectives."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def masked_mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


class BiEncoder(nn.Module):
    def __init__(self, encoder, projection_dim=0):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.projection = nn.Linear(width, projection_dim, bias=False) if projection_dim else nn.Identity()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.logit_bias = nn.Parameter(torch.tensor(-5.0))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=True).last_hidden_state
        return F.normalize(self.projection(masked_mean_pooling(hidden, attention_mask)).float(), dim=-1)

    def pair_logits(self, left, right):
        return self.logit_scale.exp().clamp(max=100) * (left * right).sum(dim=-1) + self.logit_bias


class PairwiseCosineBCELoss(nn.Module):
    def forward(self, logits, labels):
        return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


class HardNegativeInfoNCELoss(nn.Module):
    def forward(self, queries, positives, logit_scale, hard_negatives=None, *,
                positive_mask=None, valid_mask=None):
        """Score in-batch positives and an optional bank of explicit negatives.

        Masks use the combined [positives, hard_negatives] column order.
        The positive mask can keep equivalent FAQ candidates from becoming false negatives.
        """
        bank = positives if hard_negatives is None else torch.cat((positives, hard_negatives), dim=0)
        logits = (queries.float() @ bank.float().T).float() * logit_scale.exp().clamp(max=100)
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask, -torch.inf)
        if positive_mask is None:
            return F.cross_entropy(logits, torch.arange(len(queries), device=queries.device))
        return (logits.logsumexp(dim=-1) - logits.masked_fill(~positive_mask, -torch.inf).logsumexp(dim=-1)).mean()

