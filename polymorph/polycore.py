"""Compact CPU baselines with independent physical and text encoders."""
import torch
from torch import nn

from .polytext import VOCAB, ANSWERS
from .polyworld import FEATURES, ACTIONS


class Navigation(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.policy = nn.Sequential(nn.Linear(FEATURES, width), nn.Tanh(),
                                    nn.Linear(width, len(ACTIONS)))

    def forward(self, observation):
        return self.policy(observation)


class RegistryReader(nn.Module):
    def __init__(self, width=32, embedding=16):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, embedding, padding_idx=0)
        self.reader = nn.GRU(embedding, width, batch_first=True)
        self.answer = nn.Linear(width, len(ANSWERS))

    def forward(self, tokens, lengths):
        encoded, _ = self.reader(self.embedding(tokens))
        return self.answer(encoded[torch.arange(tokens.shape[0], device=tokens.device), lengths-1])

