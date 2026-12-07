"""Character-level Siamese BiLSTM with masked additive self-attention."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from src.data.text_utils import normalize_text


class CharacterVocabulary:
    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self, token_to_id, max_len=48):
        self.token_to_id = token_to_id
        self.max_len = max_len

    @classmethod
    def build(cls, texts, max_len=48):
        counts = Counter(char for text in texts for char in normalize_text(text))
        alphabet = sorted(counts, key=lambda char: (-counts[char], char))
        return cls({token: index for index, token in enumerate([cls.PAD, cls.UNK, *alphabet])}, max_len)

    def encode(self, text):
        ids = [self.token_to_id.get(char, 1) for char in normalize_text(text)[:self.max_len]] or [1]
        return ids + [0] * (self.max_len - len(ids))

    def to_dict(self):
        return {"token_to_id": self.token_to_id, "max_len": self.max_len}


class AdditiveAttentionPooling(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, width // 2)
        self.context = nn.Linear(width // 2, 1, bias=False)

    def forward(self, states, mask):
        logits = self.context(torch.tanh(self.projection(states))).squeeze(-1)
        logits = logits.float().masked_fill(~mask, torch.finfo(torch.float32).min)
        weights = logits.softmax(dim=1) * mask
        return torch.bmm(weights.to(states.dtype).unsqueeze(1), states).squeeze(1)


class SiameseBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_size=128, hidden_size=128, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.embedding_dropout = nn.Dropout1d(dropout)
        self.lstm = nn.LSTM(embedding_size, hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        width = 2 * hidden_size
        self.pool = AdditiveAttentionPooling(width)
        self.classifier = nn.Sequential(
            nn.LayerNorm(4 * width),
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def encode_sentences(self, input_ids, normalize=False):
        mask = input_ids.ne(0)
        embedded = self.embedding(input_ids)
        dropped = self.embedding_dropout(embedded.transpose(1, 2)).transpose(1, 2)
        states, _ = self.lstm(dropped)
        pooled = self.pool(states, mask)
        return F.normalize(pooled.float(), dim=-1) if normalize else pooled

    def forward(self, left, right):
        u, v = self.encode_sentences(torch.cat((left, right), dim=0)).chunk(2, dim=0)
        features = torch.cat((u, v, (u - v).abs(), u * v), dim=-1)
        return self.classifier(features).squeeze(-1)

