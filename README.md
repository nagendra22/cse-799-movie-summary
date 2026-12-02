# movie-turning-points

Predicting the five narrative turning points of a movie (Opportunity, Change of Plans,
Point of No Return, Major Setback, Climax) at the scene level.

The starting point is the task defined by TRIPOD (Papalampidi et al., EMNLP 2019) and
GraphTP (Papalampidi et al., AAAI 2021). This repo tries current approaches on the same
data, beginning with zero-shot LLM prompting over full screenplays, and then applies them
to the films in the REELMO emotion dataset.

## Status

Setup only. No experiments have been run yet.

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

## Layout

```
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

Following the GraphTP paper: Total Agreement, Partial Agreement and mean distance,
computed against the gold scene labels of the 38 test movies.
