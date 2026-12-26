# Wie viele Daten braucht ein Sentiment-Modell?

[English version](README.md)

[![Tests](https://github.com/MohamedChallou/imdb-sentiment-data-efficiency/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedChallou/imdb-sentiment-data-efficiency/actions/workflows/tests.yml)

Ein kontrolliertes Lernkurven-Experiment mit 50.000 IMDB-Filmkritiken. Es untersucht, ob einfache
oder sequenzbasierte Modelle gelabelte Daten effizienter nutzen und ab wann sich das komplexere
Modell lohnt.

**Ergebnis:** Ein kleines Bag-of-Words-Netz schlägt ein LSTM mit Attention in jedem Durchlauf mit
bis zu rund 15.000 Trainingstexten. Erst mit allen 29.634 Texten gewinnt das LSTM: 89,99 % gegenüber
88,63 % Genauigkeit, und zwar in allen fünf Wiederholungen. Eine Trainingsepoche dauert dann etwa
95-mal so lange.

![Lernkurven der drei Modelle](results/learning_curves.png)

## Ergebnisse

Genauigkeit auf den Testdaten in %, Mittelwert ± Standardabweichung über fünf Seeds:

| Trainingstexte | BoW + Feedforward-Netz | LSTM + Attention | BoW + logistische Regression |
|---:|---:|---:|---:|
| 296 (1 %) | 72,40 ± 1,79 | 55,08 ± 1,20 | 72,00 ± 1,06 |
| 592 (2 %) | 80,65 ± 1,04 | 59,62 ± 0,81 | 76,43 ± 0,93 |
| 1.482 (5 %) | 84,48 ± 0,22 | 69,95 ± 1,82 | 81,03 ± 0,36 |
| 2.964 (10 %) | 86,13 ± 0,24 | 77,02 ± 1,79 | 83,54 ± 0,38 |
| 7.408 (25 %) | 87,54 ± 0,31 | 83,24 ± 1,07 | 85,17 ± 0,36 |
| 14.816 (50 %) | 88,20 ± 0,20 | 87,21 ± 0,62 | 85,81 ± 0,07 |
| 29.634 (100 %) | 88,63 ± 0,32 | 89,99 ± 0,41 | 86,90 ± 0,04 |

- **Wenige Daten:** Mit 2.964 Texten erreicht das Feedforward-Netz bereits 86,13 %. Das sind nur 2,5
  Prozentpunkte weniger als mit der zehnfachen Datenmenge. Das LSTM liegt bei 77,02 %.
- **Wendepunkt:** Bei 50 % der Daten gewinnt das Feedforward-Netz noch in allen fünf Wiederholungen,
  im Mittel um 1,0 Punkte. Bei 100 % gewinnt das LSTM in allen fünf, im Mittel um 1,4 Punkte.
- **Aufwand:** Mit allen Daten dauert eine Epoche beim LSTM 176 s und beim Feedforward-Netz 1,9 s
  (ein CPU-Thread, ohne Tokenisierung).
- **Verneinung:** Man könnte erwarten, dass das LSTM vor allem bei Texten mit Wörtern wie „not“ oder
  „never“ gewinnt. Dort liegt die Fehlerquote beim LSTM bei 10,0 % und beim Feedforward-Netz bei
  11,5 %, bei den übrigen Texten bei 10,0 % und 10,8 %. Der Vorsprung des LSTM ist bei Verneinungen
  etwas größer. Dass die Wortreihenfolge der Grund ist, zeigt dieses Experiment aber nicht.

Alle 105 Durchläufe stehen in [`results/runs.jsonl`](results/runs.jsonl).

## Vorgehen

| | |
|---|---|
| Daten | 50.000 Texte, 424 Duplikate entfernt, stratifizierte Aufteilung 60/15/25 |
| Trainingsmengen | 1, 2, 5, 10, 25, 50 und 100 %, gleich viele Texte je Klasse, ineinander verschachtelt |
| Modelle | logistische Regression; eine verdeckte Schicht (64); LSTM (64) mit gelernter Attention |
| Gemeinsam | gleicher Tokenizer, Vokabular mit 5.000 Einträgen nur aus der jeweiligen Trainingsmenge |
| Training der Netze | Adam, Lernrate 0,001, Batchgröße 64, 5 Epochen, beste Epoche nach Validierungsgenauigkeit |
| Wiederholungen | Seeds 42 bis 46 ändern Teilmenge, Startgewichte und Reihenfolge; die Aufteilung bleibt gleich |

### Warum das Experiment so aufgebaut ist

Diese Erklärungen stammen aus meinem Kurs-Notebook, aus dem Englischen übersetzt und sprachlich
leicht überarbeitet.

- **Verschachtelte Teilmengen:** Jede größere Teilmenge enthält die kleineren vollständig. Zwischen
  den Stufen ändert sich also nur die Datenmenge und nicht, welche Beispiele verwendet werden.
- **Eigenes Vokabular je Stufe:** Jedes Modell nutzt nur Wörter aus seiner eigenen Trainingsmenge.
  Kleine Trainingsmengen profitieren so nicht indirekt von Wörtern, die nur in den vollständigen
  Daten vorkommen.
- **Längengrenze des LSTM beim 99. Perzentil:** Das LSTM sieht rund 99 % der Texte vollständig und
  damit fast denselben Inhalt wie die Bag-of-Words-Modelle, die immer den ganzen Text nutzen. Alle
  Texte auf die Länge weniger Ausreißer aufzufüllen, würde den Rechenaufwand stark erhöhen, ohne
  vergleichbar viel Information zu bringen. Das Kürzen der längsten 1 % ist ein bewusster
  Kompromiss zwischen fairem Vergleich und machbarer Laufzeit auf der CPU.
- **Feste Hyperparameter und fünf Epochen:** Ziel ist nicht, die Hyperparameter zu optimieren,
  sondern die Dateneffizienz unter kontrollierten Bedingungen zu vergleichen.
- **Warum wenige Daten so stark schaden:** Eine kleine Trainingsmenge ergibt ein kleines Vokabular.
  Viele Wörter der Validierungs- und Testdaten kamen dann im Training nie vor und werden zu `<UNK>`.
  Den Modellen fehlt damit ein großer Teil der nötigen Wortinformation. Mit wachsender
  Trainingsmenge werden weniger Wörter zu `<UNK>`.

## Vom Kursprojekt zu diesem Repository

Das Projekt entstand als mein Abschlussprojekt im Kurs *Python for Natural Language Processing*
(Heinrich-Heine-Universität Düsseldorf, Sommersemester 2026). Der
[Kursbericht](docs/course_report.pdf) (auf Englisch) beschreibt diese Fassung, ihre Zahlen stehen in
[`results/original_course_run.csv`](results/original_course_run.csv). Bei der Überarbeitung hat sich
geändert:

| | Kursprojekt | Dieses Repository |
|---|---|---|
| Wiederholungen | ein Seed | fünf Seeds |
| Duplikate | nicht geprüft; 133 von 12.500 Testtexten standen auch in den Trainingsdaten | vor der Aufteilung entfernt |
| 50 % der Daten | „LSTM zieht gleich“ (87,35 % gegenüber 87,30 %) | Feedforward-Netz in allen fünf Durchläufen vorn |
| 100 % der Daten | LSTM 0,76 Punkte vorn | LSTM 1,36 Punkte vorn |
| Zeit pro Epoche | LSTM etwa 9-mal langsamer, Tokenisierung in der Zeit enthalten | etwa 95-mal langsamer, Tokenisierung vorab erledigt |
| Code | ein Notebook | Python-Paket mit Tests |

Den einzelnen Durchlauf je Datenmenge hatte ich schon im Notebook als Einschränkung genannt: Kleine
Unterschiede bei wenigen Daten seien mit Vorsicht zu lesen und keine verlässliche Rangfolge, mehrere Seeds blieben
künftiger Arbeit überlassen. Die fünf Seeds schließen diese Lücke.

Der Bericht lässt das LSTM zu früh aufholen. Die Laufzeiten stammen außerdem von verschiedenen
Rechnern, ihre absoluten Werte sind zwischen den beiden Spalten nicht vergleichbar.

## Selbst ausführen

Benötigt wird Python 3.12 oder neuer.

```bash
git clone https://github.com/MohamedChallou/imdb-sentiment-data-efficiency.git
cd imdb-sentiment-data-efficiency
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

**Datensatz:** Die Texte liegen nicht bei, weil das
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) keine ausdrückliche
Lizenz hat. Der Code erwartet eine CSV-Datei mit den Spalten `review` und `sentiment` unter
`data/IMDB_Dataset.csv`. Für die Experimente wurde die Datei aus dem Kurs verwendet, eine
CSV-Fassung gibt es
[bei Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
Eine andere Zeilenreihenfolge führt zu einer anderen Aufteilung und leicht anderen Zahlen. Die hier
verwendete Datei hat die SHA-256-Prüfsumme
`dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2`.

```bash
# Kurzer Test: weniger als eine Minute Training
python -m imdb_data_efficiency.run --models logreg ffnn --seeds 42 --out results/quick.jsonl

# Vollständiges Experiment: rund drei CPU-Stunden, lässt sich unterbrechen und fortsetzen
python -m imdb_data_efficiency.run --out results/my_runs.jsonl

# Tabellen und Diagramm
python -m imdb_data_efficiency.report --runs results/my_runs.jsonl --out results/mine

# Tests (ohne Datensatz)
pytest
```

## Aufbau

```text
src/imdb_data_efficiency/
  data.py       Laden, Duplikate, Aufteilung, verschachtelte Teilmengen
  text.py       Tokenizer, Vokabular, Kodierung
  models.py     Feedforward-Netz, LSTM mit Attention
  training.py   Training, Auswahl der besten Epoche, Vorhersage
  run.py        Experiment und Kennzahlen
  report.py     Tabellen und Diagramm
tests/          Unit-Tests und ein kleiner Gesamtdurchlauf
results/        alle Durchläufe, Zusammenfassungen, Diagramm
docs/           ursprünglicher Kursbericht
```

## Grenzen

- Nur ein Datensatz mit klar positiven oder negativen englischen Texten; die Ergebnisse lassen sich
  nicht ohne Weiteres übertragen.
- Die Hyperparameter sind fest und nicht je Modell optimiert. Das LSTM ist meist in der fünften und
  letzten Epoche am besten, längeres Training könnte es also verbessern.
- Die Aufteilung mischt die offiziellen Trainings- und Testdaten. Die Zahlen sind deshalb nicht
  direkt mit veröffentlichten Benchmarks vergleichbar.
- Die fünf Seeds zeigen die Streuung durch Training und Stichprobe, nicht die durch die Wahl der
  Testdaten.

## Einsatz von KI

Die KI-Unterstützung im Kursprojekt ist am Ende des [Kursberichts](docs/course_report.pdf) erklärt.
Die spätere Überarbeitung entstand mit Claude (Anthropic): Claude hat das Notebook in dieses Paket
überführt, die Tests geschrieben, die Durchläufe mit fünf Seeds ausgeführt und dieses README
entworfen. Der Abschnitt zum Aufbau des Experiments und viele Kommentare im Code beruhen auf meinen
eigenen Notizen im Kurs-Notebook.

## Quelle

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
[Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL.
