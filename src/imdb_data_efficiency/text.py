"""Tokenisation, vocabulary and numeric encodings shared by all models."""

import re
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix

PAD_ID = 0
UNK_ID = 1
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+|[0-9]+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Lowercase a text and split it into words, numbers and punctuation marks."""
    return TOKEN_PATTERN.findall(text.lower())


def build_vocab(token_lists: Iterable[Sequence[str]], max_size: int = 5000) -> dict[str, int]:
    """Map the most frequent tokens to ids; ``max_size`` includes PAD and UNK."""
    counts = Counter()
    for tokens in token_lists:
        counts.update(tokens)
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for token, _ in counts.most_common(max_size - len(vocab)):
        vocab[token] = len(vocab)
    return vocab


def encode(tokens: Sequence[str], vocab: dict[str, int]) -> np.ndarray:
    """Convert tokens to ids; tokens outside the vocabulary become UNK."""
    return np.array([vocab.get(token, UNK_ID) for token in tokens], dtype=np.int64)


def count_matrix(encoded: Sequence[np.ndarray], vocab_size: int) -> csr_matrix:
    """Build a sparse document-by-token count matrix from encoded texts."""
    indptr = np.cumsum([0] + [len(ids) for ids in encoded])
    indices = np.concatenate(encoded)
    values = np.ones(len(indices), dtype=np.float32)
    matrix = csr_matrix((values, indices, indptr), shape=(len(encoded), vocab_size))
    matrix.sum_duplicates()
    return matrix
