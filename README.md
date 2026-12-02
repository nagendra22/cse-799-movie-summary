# movie-turning-points

Predicting the five narrative turning points of a movie (Opportunity, Change of Plans,
Point of No Return, Major Setback, Climax) at the scene level.

The starting point is the task defined by TRIPOD (Papalampidi et al., EMNLP 2019) and
GraphTP (Papalampidi et al., AAAI 2021). This repo tries current approaches on the same
data, beginning with zero-shot LLM prompting over full screenplays, and then applies them
to the films in the REELMO emotion dataset.

## Status

Data loading, scoring and position baselines are in place. Model experiments are in progress.

## Data

Nothing from the sources below is stored in this repo. `scripts/download_data.sh` fetches
the two GitHub repos into `external/`; the feature archive is a manual download.

| Source | What it provides | Where |
|---|---|---|
| TRIPOD | 99 screenplays, synopsis-level annotations, gold scene labels for 15 test movies | https://github.com/ppapalampidi/TRIPOD |
| GraphTP | Train/test split for 122 movies, gold scene labels for 38 test movies, silver training labels | https://github.com/ppapalampidi/GraphTP |
| TRIPOD multimodal features | One pickle per movie: scene sentences, characters, text, audio and visual features (4.94 GB) | https://datashare.ed.ac.uk/handle/10283/3819 |

A scene is a screenplay scene: the text between one `INT.`/`EXT.` heading and the next.

## Setup

```bash
bash scripts/download_data.sh
```

Then follow the printed instructions for the feature archive.

## Usage

Run from the repo root. Requires Python 3 with NumPy, and Matplotlib for the figure.

```bash
PYTHONPATH=src python3 -m unittest discover tests   # scorer tests
PYTHONPATH=src python3 -m tp.baselines              # position baselines
PYTHONPATH=src python3 -m tp.report                 # tables and figure
```

## Layout

```
src/tp/      loader (data.py), scorer (metrics.py), baselines, report builder
tests/       scorer tests
results/     scores, tables and figures
scripts/     data download
docs/        reference material
external/    third-party repos (git-ignored)
data/        downloaded features and screenplays (git-ignored)
```

## REELMO screenplay coverage

`docs/reelmo_screenplay_coverage.csv` lists the 60 REELMO films and whether a screenplay
was found in MovieSum, Script Slug, IMSDb, Daily Script or TRIPOD. Matches are by title
and year against each source's index; the scripts themselves have not been checked yet.
35 of the 60 have a match.

## Evaluation

Following the GraphTP paper, each method predicts three consecutive scenes per turning
point, scored against the gold scene labels of the 38 test movies:

- **Total Agreement (TA):** share of gold scenes that were predicted.
- **Partial Agreement (PA):** share of turning points with at least one gold scene predicted.
- **Distance (D):** closest gap between predicted and gold scenes, as a share of the
  movie's scene count, averaged over turning points. Lower is better.

## Baselines

Position-only baselines, which never read the screenplay, against the paper's numbers:

| Method | TA | PA | D |
|---|---|---|---|
| Random scenes | 2.08 | 2.96 | 35.39 |
| Theory position | 6.47 | 8.42 | 9.95 |
| Mean gold position (leave-one-out) | 10.59 | 16.32 | 7.16 |
| GraphTP (paper) | 6.76 | 10.00 | 9.62 |
| GraphTP + audiovisual (paper) | 9.12 | 12.63 | 9.77 |

The leave-one-out row takes its positions from the other test movies' gold labels, so it
is an optimistic reference, not a fair competitor. The full table is in
`results/tables/`, and `results/figures/gold_positions.png` shows where the gold turning
points fall.
