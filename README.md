# How much data does a sentiment model need?

[Deutsche Version](README.de.md)

[![Tests](https://github.com/MohamedChallou/imdb-sentiment-data-efficiency/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedChallou/imdb-sentiment-data-efficiency/actions/workflows/tests.yml)

A controlled learning-curve experiment on 50,000 IMDB movie reviews. It asks whether simple or
sequence-based models use labelled data more efficiently, and when the more complex model starts
to pay off.

**Result:** A small bag-of-words network beats an LSTM with attention in every run with up to
about 15,000 training reviews. Only with all 29,634 reviews does the LSTM win: 89.99 % against
88.63 % accuracy, in all five repetitions. One training epoch then takes about 95 times as long.

![Learning curves of the three models](results/learning_curves.png)

## Results

Test accuracy in %, mean ± standard deviation over five seeds:

| Training reviews | BoW + feedforward network | LSTM + attention | BoW + logistic regression |
|---:|---:|---:|---:|
| 296 (1%) | 72.40 ± 1.79 | 55.08 ± 1.20 | 72.00 ± 1.06 |
| 592 (2%) | 80.65 ± 1.04 | 59.62 ± 0.81 | 76.43 ± 0.93 |
| 1,482 (5%) | 84.48 ± 0.22 | 69.95 ± 1.82 | 81.03 ± 0.36 |
| 2,964 (10%) | 86.13 ± 0.24 | 77.02 ± 1.79 | 83.54 ± 0.38 |
| 7,408 (25%) | 87.54 ± 0.31 | 83.24 ± 1.07 | 85.17 ± 0.36 |
| 14,816 (50%) | 88.20 ± 0.20 | 87.21 ± 0.62 | 85.81 ± 0.07 |
| 29,634 (100%) | 88.63 ± 0.32 | 89.99 ± 0.41 | 86.90 ± 0.04 |

- **Little data:** With 2,964 reviews the feedforward network already reaches 86.13 %, only 2.5
  percentage points below its result with ten times the data. The LSTM is at 77.02 %.
- **Crossover:** At 50 % of the data the feedforward network still wins in all five repetitions,
  by 1.0 points on average. At 100 % the LSTM wins in all five, by 1.4 points.
- **Cost:** At full size, one epoch takes 176 s for the LSTM and 1.9 s for the feedforward network
  (one CPU thread, tokenisation excluded).
- **Negation:** One might expect the LSTM to gain most on reviews with words such as "not" or
  "never". The error rate on these reviews is 10.0 % for the LSTM and 11.5 % for the feedforward
  network; on the other reviews it is 10.0 % and 10.8 %. The LSTM's lead is somewhat larger with
  negation, but this experiment does not show that word order is the cause.

All 105 runs are in [`results/runs.jsonl`](results/runs.jsonl).

## Method

| | |
|---|---|
| Data | 50,000 reviews, 424 duplicates removed, stratified 60/15/25 split |
| Training subsets | 1, 2, 5, 10, 25, 50 and 100 %, class-balanced and nested |
| Models | logistic regression; one hidden layer (64); LSTM (64) with learned attention |
| Shared settings | same tokeniser, 5,000-word vocabulary built from each subset only |
| Neural training | Adam, learning rate 0.001, batch size 64, 5 epochs, best epoch by validation accuracy |
| Repetitions | seeds 42 to 46 change subset, initialisation and batch order; the split stays fixed |

### Why the experiment is set up this way

These explanations come from my course notebook, with the language lightly edited.

- **Nested subsets:** Every larger subset fully contains the smaller ones. The only factor that
  varies across fractions is the amount of data, not which specific examples are used.
- **A separate vocabulary per fraction:** Each model only uses words that occur in its own training
  subset. Smaller training sets cannot benefit indirectly from words seen only in the full set.
- **LSTM length limit at the 99th percentile:** The LSTM sees the complete text of about 99 % of the
  reviews, so it has nearly the same content as the bag-of-words models, which always use the full
  review. Padding every review to the length of a few extreme outliers would drastically increase
  computation without adding comparable information. Truncating the longest 1 % is a deliberate
  trade-off between a fair comparison and a feasible runtime on a CPU.
- **Fixed hyperparameters and five epochs:** The goal is not to optimise hyperparameters but to
  compare data efficiency under controlled conditions.
- **Why little data hurts so much:** A small subset produces a small vocabulary. Many words in the
  validation and test sets were then never seen in training and become `<UNK>`. The models lose much
  of the lexical information they need. As the training set grows, fewer words fall back to `<UNK>`.

## From course project to this repository

The project began as my final project for the course *Python for Natural Language Processing*
(Heinrich Heine University Düsseldorf, summer semester 2026). The
[course report](docs/course_report.pdf) describes that version, and its numbers are kept in
[`results/original_course_run.csv`](results/original_course_run.csv). The revision changed:

| | Course project | This repository |
|---|---|---|
| Repetitions | one seed | five seeds |
| Duplicates | not checked; 133 of 12,500 test reviews also appeared in the training data | removed before the split |
| 50 % of the data | "LSTM draws level" (87.35 % against 87.30 %) | feedforward network ahead in all five runs |
| 100 % of the data | LSTM ahead by 0.76 points | LSTM ahead by 1.36 points |
| Time per epoch | LSTM about 9 times slower, with tokenisation inside the timed epoch | about 95 times slower, with tokenisation done beforehand |
| Code | one notebook | Python package with tests |

In the notebook I had already named the single run per data size as a limitation: small differences
at low data sizes should be "read with caution rather than as reliable rankings", and averaging over several seeds was
left for future work. The five seeds close that gap.

The report overstates how early the LSTM catches up. Runtimes also come from different
computers and should not be compared across the two columns in absolute terms.

## Run it yourself

Requires Python 3.12 or newer.

```bash
git clone https://github.com/MohamedChallou/imdb-sentiment-data-efficiency.git
cd imdb-sentiment-data-efficiency
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

**Dataset:** The reviews are not included because the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) has no explicit
licence. The code expects a CSV with the columns `review` and `sentiment` at
`data/IMDB_Dataset.csv`. The experiments used the copy from the course; a CSV version is available
[on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
A different row order leads to a different split and slightly different numbers. The file used here
has the SHA-256 checksum `dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2`.

```bash
# Quick check: under a minute of training
python -m imdb_data_efficiency.run --models logreg ffnn --seeds 42 --out results/quick.jsonl

# Full experiment: roughly three CPU hours; can be interrupted and resumed
python -m imdb_data_efficiency.run --out results/my_runs.jsonl

# Tables and figure
python -m imdb_data_efficiency.report --runs results/my_runs.jsonl --out results/mine

# Tests (no dataset needed)
pytest
```

## Structure

```text
src/imdb_data_efficiency/
  data.py       loading, duplicates, split, nested subsets
  text.py       tokeniser, vocabulary, encodings
  models.py     feedforward network, LSTM with attention
  training.py   training, checkpoint selection, prediction
  run.py        experiment and metrics
  report.py     tables and figure
tests/          unit tests and a small end-to-end run
results/        all runs, summaries, figure
docs/           original course report
```

## Limitations

- One dataset with strongly polarised English reviews; the results do not transfer automatically.
- Hyperparameters are fixed, not tuned per model. The LSTM usually performs best in the fifth and
  last epoch, so longer training could improve it.
- The split mixes the official IMDB training and test sets. The numbers are not directly
  comparable with published benchmarks.
- Five seeds show the spread caused by training and sampling, not by the choice of test set.

## Use of AI

AI assistance during the course project is declared at the end of the
[course report](docs/course_report.pdf). The later revision was done with Claude (Anthropic): it
restructured the notebook into this package, wrote the tests, carried out the five-seed runs and
drafted this README. The section on the experiment setup and many code comments are based on my own
notes in the course notebook.

## Reference

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
[Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL.
