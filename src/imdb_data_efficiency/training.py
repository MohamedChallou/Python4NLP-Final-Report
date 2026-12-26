"""Training and evaluation of the three model families."""

import copy
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .models import BowFeedForward, LstmAttention
from .text import PAD_ID, build_vocab, count_matrix, encode

VOCAB_SIZE = 5000
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

# Turns row indices into the inputs of a model.
Batcher = Callable[[np.ndarray], tuple[torch.Tensor, ...]]


@dataclass
class TextSet:
    """Tokenised texts with their labels."""

    tokens: Sequence[Sequence[str]]
    labels: np.ndarray


@dataclass
class TrainingLog:
    seconds: float  # one fit() for logistic regression, mean epoch for neural models
    best_epoch: int | None = None
    validation_accuracy: list[float] = field(default_factory=list)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bow_batcher(tokens: Sequence[Sequence[str]], vocab: dict[str, int]) -> Batcher:
    matrix = count_matrix([encode(t, vocab) for t in tokens], len(vocab))
    return lambda rows: (torch.from_numpy(matrix[rows].toarray()),)


def sequence_batcher(
    tokens: Sequence[Sequence[str]], vocab: dict[str, int], max_length: int
) -> Batcher:
    encoded = [torch.from_numpy(encode(t[:max_length], vocab)) for t in tokens]

    def make_batch(rows: np.ndarray) -> tuple[torch.Tensor, ...]:
        batch = [encoded[row] for row in rows]
        lengths = torch.tensor([len(ids) for ids in batch])
        return pad_sequence(batch, batch_first=True, padding_value=PAD_ID), lengths

    return make_batch


def batches(order: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(order), BATCH_SIZE):
        yield order[start : start + BATCH_SIZE]


def train_epoch(
    model: nn.Module, make_batch: Batcher, labels: np.ndarray, optimizer: torch.optim.Optimizer
) -> None:
    model.train()
    targets = torch.tensor(labels)
    for rows in batches(torch.randperm(len(labels)).numpy()):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(*make_batch(rows)), targets[rows])
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model: nn.Module, make_batch: Batcher, order: np.ndarray) -> np.ndarray:
    """Predict all rows. ``order`` groups texts of similar length to avoid needless padding."""
    model.eval()
    predictions = np.empty(len(order), dtype=np.int64)
    for rows in batches(order):
        predictions[rows] = model(*make_batch(rows)).argmax(dim=1).numpy()
    return predictions


def length_order(tokens: Sequence[Sequence[str]]) -> np.ndarray:
    return np.argsort([len(t) for t in tokens], kind="stable")


def fit_neural(
    model: nn.Module,
    make_batcher: Callable[[Sequence[Sequence[str]]], Batcher],
    train: TextSet,
    validation: TextSet,
    epochs: int = EPOCHS,
) -> TrainingLog:
    """Train for a fixed budget, then restore the epoch with the best validation accuracy."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_batches = make_batcher(train.tokens)
    validation_batches = make_batcher(validation.tokens)
    validation_order = length_order(validation.tokens)
    history, epoch_seconds = [], []
    best_state = None
    for _ in range(epochs):
        start = time.perf_counter()
        train_epoch(model, train_batches, train.labels, optimizer)
        epoch_seconds.append(time.perf_counter() - start)

        predictions = predict(model, validation_batches, validation_order)
        accuracy = accuracy_score(validation.labels, predictions)
        if not history or accuracy > max(history):
            best_state = copy.deepcopy(model.state_dict())
        history.append(accuracy)
    model.load_state_dict(best_state)
    return TrainingLog(
        seconds=float(np.mean(epoch_seconds)),
        best_epoch=int(np.argmax(history)) + 1,
        validation_accuracy=history,
    )


def run_logreg(train: TextSet, test: TextSet, seed: int) -> tuple[np.ndarray, TrainingLog]:
    # Builds the vocabulary of the most frequent tokens and turns every review into a count vector.
    # The order of the words gets lost.
    vectorizer = CountVectorizer(max_features=VOCAB_SIZE, analyzer=lambda tokens: tokens)
    features = vectorizer.fit_transform(train.tokens)
    # The model learns which words belong more likely to positive or negative reviews.
    classifier = LogisticRegression(max_iter=1000, random_state=seed)
    start = time.perf_counter()
    classifier.fit(features, train.labels)
    seconds = time.perf_counter() - start
    predictions = classifier.predict(vectorizer.transform(test.tokens))
    return predictions, TrainingLog(seconds)


def run_neural(
    name: str, train: TextSet, validation: TextSet, test: TextSet, max_length: int
) -> tuple[np.ndarray, TrainingLog]:
    # Each fraction uses its own vocabulary, so the test set must be encoded with the vocabulary of
    # that fraction. Otherwise the same token id would represent different words in the training
    # and test set, which would make the evaluation invalid.
    vocab = build_vocab(train.tokens, VOCAB_SIZE)
    # A new model for each fraction, so that no model is trained on several fractions.
    if name == "ffnn":
        model = BowFeedForward(len(vocab))
        make_batcher = partial(bow_batcher, vocab=vocab)
    else:
        model = LstmAttention(len(vocab))
        make_batcher = partial(sequence_batcher, vocab=vocab, max_length=max_length)
    log = fit_neural(model, make_batcher, train, validation)
    return predict(model, make_batcher(test.tokens), length_order(test.tokens)), log


def run_model(
    name: str, train: TextSet, validation: TextSet, test: TextSet, seed: int, max_length: int
) -> tuple[np.ndarray, TrainingLog]:
    """Train one model from scratch and return its test predictions and training log."""
    seed_everything(seed)
    if name == "logreg":
        return run_logreg(train, test, seed)
    return run_neural(name, train, validation, test, max_length)
