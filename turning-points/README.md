# Turning points: the five narrative turning points of a film

This component predicts the five narrative turning points of a movie (Opportunity, Change of
Plans, Point of No Return, Major Setback, Climax) at the scene level.

The starting point is the task defined by TRIPOD (Papalampidi et al., EMNLP 2019) and
GraphTP (Papalampidi et al., AAAI 2021). This component tries a current approach on the same
data, zero-shot LLM prompting over full screenplays, and applies it to films outside the
dataset. The summarization component keeps the scenes it picks.

## Status

A checkpoint. In place: data loading, scoring, position baselines, a zero-shot LLM baseline with
three local models, checks for memorisation, and prediction for a film outside TRIPOD. The next
step is to replace the zero-shot model with a fine-tuned omni model that works from the video.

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
python3 -m venv .venv && .venv/bin/python -m pip install -e .   # then `python -m tp....` works from any folder
bash scripts/download_data.sh                                   # only for the analyses; prints how to get the feature archive
```

Also needed: [Ollama](https://ollama.com) serving the model locally with a context window of at
least 131072 tokens (for any run that calls a model), and `pdftotext` to read a screenplay PDF.

## Predicting a new film

```bash
python -m tp.predict <screenplay.pdf or .txt> --name <film> --model gemma4:31b [--out <file>]
```

The screenplay is turned into numbered scenes, the model reads all of them and picks one scene
per turning point, and the result is saved (without `--out`, to
`results/zero_shot/<model>/<film>.json`). The result names each pick by its scene number and
heading in the screenplay, with the model's reason. A film outside TRIPOD has no gold labels,
so nothing is scored. For Valkaama this takes about three minutes.

From the repository root, `./run_film.sh <film> turning-points` runs this and writes
`data/work/<film>/turning_points/<model>.json`, which the summarization component reads. That
component maps the picks to times in the film through its screenplay alignment.
`tp.screenplay` and `tp.zero_shot --movie` are the two steps `tp.predict` combines.

## Reproducing the analyses

To rebuild every table and figure from the saved model answers, without running a model:

```bash
bash scripts/rebuild_tables.sh
```

To run the models again (each is resumable and skips movies that have a saved answer):

```bash
python -m tp.zero_shot --model gemma4:31b      # all 38 test movies; also qwen3.8:27b and gpt-oss:120b
python -m tp.closed_book --model gemma4:31b    # title-only control
python -m tp.popularity                        # Wikipedia page views (needs internet)
```

The single steps behind the rebuild script are `tp.baselines`, `tp.zero_shot --score-only`,
`tp.closed_book --score-only`, `tp.report`, `tp.analysis` and `tp.memorisation`. The scorer's
tests run with `python -m unittest discover tests`.

## Layout

```
src/tp/      loader (data.py), scorer (metrics.py), baselines, zero-shot runner, new-film
             prediction (screenplay.py, predict.py), report builder, analysis, memorisation checks
tests/       scorer tests
results/     saved model answers, scores, tables and figures
scripts/     data download, table rebuild
external/    third-party repos (git-ignored)
data/        downloaded features and screenplay scenes (git-ignored)
```

## Evaluation

Following the GraphTP paper, each method predicts three consecutive scenes per turning
point, scored against the gold scene labels of the 38 test movies:

- **Total Agreement (TA):** share of gold scenes that were predicted.
- **Partial Agreement (PA):** share of turning points with at least one gold scene predicted.
- **Distance (D):** closest gap between predicted and gold scenes, as a share of the
  movie's scene count, averaged over turning points. Lower is better.

## Results

38 test movies. Brackets are 95% bootstrap intervals from resampling movies.

| Method | TA | PA | D |
|---|---|---|---|
| Random scenes | 2.08 | 2.96 | 35.39 |
| Theory position | 6.47 | 8.42 | 9.95 |
| Mean gold position (leave-one-out) | 10.59 | 16.32 | 7.16 |
| gemma4:31b, zero-shot | 25.29 [18.58, 32.08] | 34.74 [27.37, 42.11] | 9.00 [7.33, 10.87] |
| qwen3.8:27b, zero-shot | 21.47 [16.43, 26.97] | 30.53 [24.74, 35.79] | 8.72 [7.31, 10.21] |
| gpt-oss:120b, zero-shot | 11.18 [7.57, 14.75] | 15.26 [11.05, 19.47] | 22.29 [19.79, 24.89] |
| GraphTP (paper) | 6.76 | 10.00 | 9.62 |
| GraphTP + audiovisual (paper) | 9.12 | 12.63 | 9.77 |

**Position baselines** never read the screenplay. The leave-one-out row takes its positions
from the other test movies' gold labels, so it is an optimistic reference, not a fair
competitor.

**Zero-shot** gives a local LLM the whole screenplay as numbered scenes, without the title,
and asks for one scene per turning point; that scene and its two neighbours are scored.
Nothing is trained and the prompt was not tuned. The screenplay text is the preprocessed
version from the feature archive (lowercased, no punctuation or scene headings).

What the breakdowns in `results/tables/analysis.md` show:

- Gemma and Qwen find more gold scenes than position guessing on the same movies
  (TA +14.71 [+8.77, +20.95] and +10.88 [+5.46, +16.76]); the two do not differ reliably
  from each other. gpt-oss does not beat position guessing.
- On distance, no model beats position guessing. All three pick too early in the film,
  most of all for Point of No Return (`results/figures/position_error.png`).
- Climax is hit most often (about two thirds of movies for Gemma and Qwen) and Point of No
  Return least (13% and 5%).

### Is it memorisation?

Two checks, in `results/memorisation/memorisation.md`:

| Model | Title only (TA) | Reading (TA) | Gain from reading |
|---|---|---|---|
| gemma4:31b | 8.24 | 25.29 | +17.06 [+10.70, +23.23] |
| qwen3.8:27b | 8.82 | 21.47 | +12.65 [+7.37, +18.49] |
| gpt-oss:120b | 3.24 | 11.18 | +7.94 [+4.28, +11.82] |

- **Title only:** the model gets the film's title and scene count, with no screenplay. Every
  model says it knows every film, yet none reaches the mean gold position baseline (10.59).
- **Popularity:** a film's Wikipedia page views in 2025 do not predict its score for Gemma
  or Qwen (rank correlation -0.11 and +0.10). They do for gpt-oss (+0.39, p = 0.016).

So recall of the films does not explain the scores. Not tested: whether knowing a plot
helps a model while it reads. That needs renamed characters or films the models have not
seen. One title-only answer (Gemma, *Easy A*) was produced with the model's reasoning
switched off, because its reasoning did not terminate.

The full table, with the paper's other rows, is in `results/tables/`.
`results/figures/gold_positions.png` shows where the gold turning points fall.
