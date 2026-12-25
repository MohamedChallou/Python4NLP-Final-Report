"""The two neural classifiers. The logistic regression comes from scikit-learn."""

import torch
from torch import nn

from .text import PAD_ID


class BowFeedForward(nn.Module):
    """Bag-of-words counts -> hidden ReLU layer -> class scores."""

    def __init__(self, vocab_size: int, hidden_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        return self.net(counts)


class LstmAttention(nn.Module):
    """Embedding -> LSTM -> attention-weighted mean of all hidden states -> class scores.

    The classification uses not only the last hidden state but the most important ones. An LSTM
    can deal better with longer sentences than a plain RNN.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 2,
    ):
        super().__init__()
        # Converts token ids into embedding vectors.
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        # Gives each hidden state a score for its importance to the classification. Hidden states
        # that often help to classify correctly get higher scores.
        self.score = nn.Linear(hidden_dim, 1)
        # Converts the weighted hidden state into one score per class.
        self.output = nn.Linear(hidden_dim, num_classes)

    def attention_weights(self, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(states.size(1), device=states.device)
        is_padding = positions >= lengths.unsqueeze(1)
        scores = self.score(states).squeeze(-1).masked_fill(is_padding, float("-inf"))
        return torch.softmax(scores, dim=1)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # The hidden state is what the model has learned so far. It is updated with each embedding
        # in the sequence, and ``states`` contains the hidden state of every step.
        # Padding sits at the end, so it cannot influence the states of the real tokens.
        states, _ = self.lstm(self.embedding(token_ids))
        weights = self.attention_weights(states, lengths)
        # Attention computes a weighted combination of the LSTM hidden states.
        context = (states * weights.unsqueeze(-1)).sum(dim=1)
        return self.output(context)
