"""Cross-encoder fusion head and symmetric R-Drop objective."""

import torch
from torch import nn
from torch.nn import functional as F

from src.models.bi_encoder import masked_mean_pooling


class CrossEncoder(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        width = 2 * encoder.config.hidden_size
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 2))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=True).last_hidden_state
        return self.score_states(states, attention_mask)

    def score_states(self, states, attention_mask):
        features = torch.cat((states[:, 0], masked_mean_pooling(states, attention_mask)), dim=-1)
        return self.classifier(features)

    def paired_forward(self, inputs, trainable_layers):
        """Run two dropout paths after one deterministic frozen prefix."""
        blocks = self.encoder.encoder.layer
        frozen = blocks[:-trainable_layers]
        if self.encoder.embeddings.training or any(block.training for block in frozen):
            raise ValueError("R-Drop prefix sharing requires a deterministic, evaluation-mode prefix")
        suffix = blocks[-trainable_layers:]
        boundary = []

        def capture(_block, args, kwargs):
            boundary.append((args, kwargs))

        with suffix[0].register_forward_pre_hook(capture, with_kwargs=True):
            first = self(**inputs)
        args, kwargs = boundary[0]
        states = args[0]
        for block in suffix:
            states = block(states, *args[1:], **kwargs)[0]
        second = self.score_states(states, inputs["attention_mask"])
        return first, second

    @staticmethod
    def positive_scores(logits):
        return logits.float().softmax(dim=-1)[:, 1]


def rdrop_loss(first, second, labels, alpha):
    first, second = first.float(), second.float()
    ce = (F.cross_entropy(first, labels) + F.cross_entropy(second, labels)) / 2
    first_log, second_log = first.log_softmax(dim=-1), second.log_softmax(dim=-1)
    divergence = (F.kl_div(first_log, second_log, reduction="batchmean", log_target=True)
                  + F.kl_div(second_log, first_log, reduction="batchmean", log_target=True)) / 2
    return ce + alpha * divergence

