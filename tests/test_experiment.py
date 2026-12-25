import json

import numpy as np
import pandas as pd
import pytest
import torch

from imdb_data_efficiency.data import drop_duplicates, load_reviews, nested_subset, split_reviews
from imdb_data_efficiency.models import LstmAttention
from imdb_data_efficiency.run import run_experiment
from imdb_data_efficiency.text import UNK_ID, build_vocab, count_matrix, encode, tokenize


@pytest.fixture
def reviews() -> pd.DataFrame:
    """200 distinct artificial reviews whose sentiment depends on a single word."""
    rows = [
        {"text": f"Film number {i} was {'great' if i % 2 else 'not good, awful'}!", "label": i % 2}
        for i in range(200)
    ]
    return pd.DataFrame(rows)


def test_tokenize_splits_words_numbers_and_punctuation():
    assert tokenize("Not good: 2/10!") == ["not", "good", ":", "2", "/", "10", "!"]


def test_vocab_is_limited_and_keeps_most_frequent_tokens():
    vocab = build_vocab([["a", "a", "b", "b", "c"]], max_size=4)
    assert vocab == {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3}
    assert encode(["c", "a"], vocab).tolist() == [UNK_ID, 2]


def test_count_matrix_counts_repeated_tokens():
    matrix = count_matrix([np.array([2, 2, 1]), np.array([3])], vocab_size=4)
    assert matrix.toarray().tolist() == [[0, 1, 2, 0], [0, 0, 0, 1]]


def test_load_reviews_maps_labels(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text("review,sentiment\nfine,positive\nbad,negative\n")
    assert load_reviews(path)["label"].tolist() == [1, 0]


def test_missing_dataset_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_reviews(tmp_path / "missing.csv")


def test_duplicates_are_found_despite_different_markup():
    frame = pd.DataFrame({"text": ["Good film.<br />Yes!", "good film. Yes", "Bad"], "label": 1})
    assert drop_duplicates(frame)["text"].tolist() == ["Good film.<br />Yes!", "Bad"]


def test_splits_do_not_overlap(reviews):
    splits = split_reviews(reviews)
    parts = [set(part["text"]) for part in (splits.train, splits.validation, splits.test)]
    assert [len(part) for part in parts] == [120, 30, 50]
    assert len(set.union(*parts)) == len(reviews)


def test_subsets_are_balanced_and_nested(reviews):
    small, large = (nested_subset(reviews, fraction, seed=1) for fraction in (0.1, 0.5))
    assert small["label"].value_counts().to_dict() == {0: 10, 1: 10}
    assert set(small["text"]) < set(large["text"])
    assert set(small["text"]) != set(nested_subset(reviews, 0.1, seed=2)["text"])


def test_padding_does_not_change_lstm_output():
    torch.manual_seed(0)
    model = LstmAttention(vocab_size=20).eval()
    short = torch.tensor([[2, 3, 4]])
    padded = torch.tensor([[2, 3, 4, 0, 0, 0]])
    lengths = torch.tensor([3])
    torch.testing.assert_close(model(short, lengths), model(padded, lengths))


def test_attention_ignores_padding():
    model = LstmAttention(vocab_size=20)
    weights = model.attention_weights(torch.randn(1, 5, 64), torch.tensor([3]))
    assert weights[0, 3:].tolist() == [0, 0]
    assert weights.sum().item() == pytest.approx(1)


def test_experiment_learns_and_resumes(reviews, tmp_path):
    out = tmp_path / "runs.jsonl"
    models = ["logreg", "ffnn", "lstm"]
    run_experiment(reviews, models, [0.5, 1.0], [1], out)
    runs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(runs) == 6
    assert all(run["accuracy"] == 1 for run in runs if run["model"] == "logreg")

    run_experiment(reviews, models, [0.5, 1.0], [1], out)
    assert len(out.read_text().splitlines()) == 6
