"""Summarise all runs in tables and draw the learning curves."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

LABELS = {
    "ffnn": "BoW + feedforward network",
    "lstm": "LSTM + attention",
    "logreg": "BoW + logistic regression",
}
COLORS = {"ffnn": "#257de0", "lstm": "#f47230", "logreg": "#00b894"}
MARKERS = {"ffnn": "o", "lstm": "s", "logreg": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation over all seeds."""
    summary = runs.groupby(["model", "fraction"]).agg(
        train_examples=("train_examples", "first"),
        seeds=("seed", "nunique"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        seconds_mean=("seconds", "mean"),
    )
    return summary.reset_index()


def compare(runs: pd.DataFrame, first: str = "lstm", second: str = "ffnn") -> pd.DataFrame:
    """Accuracy difference of two models that saw the same training subset."""
    accuracy = runs.pivot(index=["fraction", "seed"], columns="model", values="accuracy")
    difference = (accuracy[first] - accuracy[second]).groupby("fraction")
    return pd.DataFrame(
        {
            "difference_mean": difference.mean(),
            "difference_std": difference.std(),
            "difference_min": difference.min(),
            "difference_max": difference.max(),
            f"{first}_wins": difference.agg(lambda values: (values > 0).sum()),
            "seeds": difference.count(),
        }
    ).reset_index()


def style_axis(axis: plt.Axes, title: str, sizes: pd.Series) -> None:
    axis.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator(sorted(sizes.unique())))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.set_xlabel("Training reviews (log scale)", color=MUTED)
    axis.tick_params(colors=MUTED, length=0, labelsize=8.5)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def plot_learning_curves(summary: pd.DataFrame, path: Path) -> None:
    figure, (accuracy, runtime) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for model, label in LABELS.items():
        rows = summary[summary["model"] == model].sort_values("fraction")
        style = {
            "color": COLORS[model],
            "marker": MARKERS[model],
            "markersize": 7,
            "markeredgecolor": "white",
            "linewidth": 2,
            "label": label,
        }
        accuracy.errorbar(
            rows["train_examples"],
            100 * rows["accuracy_mean"],
            yerr=100 * rows["accuracy_std"],
            capsize=3,
            elinewidth=1.2,
            **style,
        )
        if model != "logreg":  # one fit() is not comparable with one epoch
            runtime.plot(rows["train_examples"], rows["seconds_mean"], **style)

    seeds = summary["seeds"].min()
    sizes = summary["train_examples"]
    style_axis(accuracy, f"Test accuracy in % (mean ± SD, {seeds} seeds)", sizes)
    style_axis(runtime, "Training time per epoch in seconds (log scale)", sizes)
    runtime.set_yscale("log")
    runtime.yaxis.set_minor_locator(NullLocator())
    runtime.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    accuracy.legend(loc="lower right", frameon=False, labelcolor=INK)
    runtime.legend(loc="upper left", frameon=False, labelcolor=INK)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def markdown_table(summary: pd.DataFrame) -> str:
    lines = [
        "| Training reviews | " + " | ".join(LABELS.values()) + " |",
        "|---:|" + "---:|" * len(LABELS),
    ]
    for (fraction, examples), rows in summary.groupby(["fraction", "train_examples"]):
        by_model = rows.set_index("model")
        cells = [
            f"{100 * by_model.loc[m, 'accuracy_mean']:.2f} ± "
            f"{100 * by_model.loc[m, 'accuracy_std']:.2f}"
            for m in LABELS
        ]
        lines.append(f"| {examples:,} ({fraction:.0%}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = pd.read_json(args.runs, lines=True)
    summary = summarize(runs)
    differences = compare(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.round(5).to_csv(args.out / "summary.csv", index=False)
    differences.round(5).to_csv(args.out / "lstm_vs_ffnn.csv", index=False)
    plot_learning_curves(summary, args.out / "learning_curves.png")
    print(markdown_table(summary))
    print()
    print(differences.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
