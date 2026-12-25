"""Loading, de-duplication, splitting and nested sampling of the IMDB reviews."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_reviews(path: str | Path) -> pd.DataFrame:
    """Read the CSV and return the columns ``text`` and ``label`` (1 = positive)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See the 'Dataset' section of the README.")
    raw = pd.read_csv(path)
    # Map the textual labels {"negative", "positive"} to the numerical labels {0, 1}.
    labels = raw["sentiment"].map({"negative": 0, "positive": 1})
    if labels.isna().any():
        raise ValueError("The column 'sentiment' may only contain 'positive' and 'negative'.")
    return pd.DataFrame({"text": raw["review"].astype(str), "label": labels.astype(int)})


def normalize(texts: pd.Series) -> pd.Series:
    """Reduce texts to lowercase words, so that copies differing in markup still match."""
    return (
        texts.str.lower()
        .str.replace("<br />", " ", regex=False)
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )


def drop_duplicates(reviews: pd.DataFrame) -> pd.DataFrame:
    """Keep only the first copy of every review."""
    return reviews[~normalize(reviews["text"]).duplicated()].reset_index(drop=True)


def split_reviews(reviews: pd.DataFrame, seed: int = SPLIT_SEED) -> Splits:
    """Stratified split into 60 % training, 15 % validation and 25 % test data.

    The validation set selects the best epoch. The test set stays untouched during training and
    checkpoint selection, so the final score reflects how well a model generalises to new
    examples. Stratification keeps the distribution of positive and negative reviews.
    """
    rest, test = train_test_split(
        reviews, test_size=0.25, random_state=seed, stratify=reviews["label"]
    )
    train, validation = train_test_split(
        rest, test_size=0.20, random_state=seed, stratify=rest["label"]
    )
    return Splits(*(part.reset_index(drop=True) for part in (train, validation, test)))


def nested_subset(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Draw a class-balanced subset; for one seed, larger subsets contain smaller ones.

    Each class is shuffled once with a fixed seed and every fraction takes the first k examples.
    The only factor that varies across fractions is therefore the amount of data, not which
    specific examples are used.
    """
    per_class = round(fraction * train["label"].value_counts().min())
    parts = [
        group.sample(frac=1.0, random_state=seed).iloc[:per_class]
        for _, group in train.groupby("label")
    ]
    return pd.concat(parts)
