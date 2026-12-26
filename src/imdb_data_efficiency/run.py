"""Run the learning-curve experiment and append every run to a JSON Lines file.

Finished runs are skipped, so an interrupted experiment can simply be started again.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import drop_duplicates, load_reviews, nested_subset, split_reviews
from .text import tokenize
from .training import TextSet, run_model

MODELS = ("logreg", "ffnn", "lstm")
FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)
SEEDS = (42, 43, 44, 45, 46)
NEGATION = r"\b(?:not|no|never)\b|n't\b"


def score(labels: np.ndarray, predictions: np.ndarray, negated: np.ndarray) -> dict:
    """Test metrics of one run, including error rates with and without negation words."""
    wrong = labels != predictions
    _, false_positives, false_negatives, _ = confusion_matrix(labels, predictions).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "error_rate_negated": float(wrong[negated].mean()),
        "error_rate_not_negated": float(wrong[~negated].mean()),
    }


def finished_runs(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    return {(run["model"], run["fraction"], run["seed"]) for run in runs}


def run_experiment(
    reviews: pd.DataFrame, models: list[str], fractions: list[float], seeds: list[int], out: Path
) -> None:
    splits = split_reviews(reviews)
    train = splits.train.assign(tokens=splits.train["text"].map(tokenize))
    validation, test = (
        TextSet(part["text"].map(tokenize).tolist(), part["label"].to_numpy())
        for part in (splits.validation, splits.test)
    )
    negated = splits.test["text"].str.contains(NEGATION, case=False, regex=True).to_numpy()
    # The maximum length is determined on the training set, so the test set stays untouched until
    # the evaluation. The 99th percentile keeps the full text of about 99 % of the reviews and
    # avoids the extreme padding cost of the single longest review.
    max_length = int(np.percentile(train["tokens"].map(len), 99))
    print(f"train/validation/test: {len(train)}/{len(validation.labels)}/{len(test.labels)}")
    print(f"maximum LSTM length: {max_length} tokens")

    out.parent.mkdir(parents=True, exist_ok=True)
    done = finished_runs(out)
    for seed in seeds:
        for fraction in fractions:
            subset = nested_subset(train, fraction, seed)
            train_set = TextSet(subset["tokens"].tolist(), subset["label"].to_numpy())
            for model in models:
                if (model, fraction, seed) in done:
                    continue
                predictions, log = run_model(model, train_set, validation, test, seed, max_length)
                record = {
                    "model": model,
                    "fraction": fraction,
                    "train_examples": len(subset),
                    "seed": seed,
                    **score(test.labels, predictions, negated),
                    "seconds": log.seconds,
                    "best_epoch": log.best_epoch,
                    "validation_accuracy": log.validation_accuracy,
                }
                with out.open("a") as file:
                    file.write(json.dumps(record) + "\n")
                print(
                    f"seed {seed} | {fraction:4.0%} | {model:6} | "
                    f"accuracy {record['accuracy']:.4f} | {log.seconds:.1f} s",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/IMDB_Dataset.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/runs.jsonl"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--fractions", nargs="+", type=float, default=list(FRACTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--threads", type=int, help="number of CPU threads for PyTorch")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="skip the de-duplication, as in the original course project",
    )
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    reviews = load_reviews(args.data)
    if not args.keep_duplicates:
        total = len(reviews)
        reviews = drop_duplicates(reviews)
        print(f"removed {total - len(reviews)} duplicate reviews")
    run_experiment(reviews, args.models, args.fractions, args.seeds, args.out)


if __name__ == "__main__":
    main()
