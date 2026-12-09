# Emotion: what viewers feel over the course of a film

This component predicts 20 viewer emotions for every 30 seconds of a film. It has two parts:

- **Analyses** on the REELMO dataset: how well can viewer emotion be predicted, and from which
  input?
- **Prediction for a new film**, from its subtitles, with the model trained in those analyses.
  The summarization component reads the result.

## Data

REELMO (Sampaolo, Handjaras, Lettieri and Cecchetti, [*Lights, Camera, Emotion: REELMO's 1060
Hours of Affective Reports to Explore Emotions in Naturalistic Contexts*](https://doi.org/10.1038/s41597-025-05159-6),
Scientific Data 12, 797, 2025; data on Figshare, [doi:10.6084/m9.figshare.28255745](https://doi.org/10.6084/m9.figshare.28255745))
holds second-by-second ratings of 20
emotions by 10 viewers per movie, for 60 feature films, with precomputed picture, sound and word
features. It is distributed on Figshare as one archive per movie, under a Creative Commons
Attribution (CC BY) licence. It does not include the films.
This project uses 59 of the 60 movies: 353,865 seconds, or 11,432 windows of 30 seconds.
[DATA_NOTES.md](DATA_NOTES.md) describes the files in detail.

The target for a window is the fraction of viewers reporting each emotion. Every score below is
the correlation between prediction and target, per emotion and movie, averaged over the 20
emotions and then over movies, always on movies the model was not trained on.

## Results

**Leave-one-movie-out on 59 movies, REELMO's own features** (`reports/run_59_movies/`)

| Model | Mean correlation |
|---|---|
| Ridge regression, all features | +0.222 |
| GRU reading the windows in order | +0.237 |
| Ridge and GRU averaged | +0.252 |
| Ridge on picture only / sound only / words only | +0.111 / +0.185 / +0.151 |

Two halves of a movie's ten viewers agree with each other at +0.37, which puts these numbers in
proportion (`notebooks/01_rater_agreement.ipynb`, `notebooks/02_which_input_predicts_best.ipynb`).

**Dialogue read by an omni model** (`reports/thor/text/`). The subtitles are read by
Qwen2.5-Omni-7B and its hidden states replace REELMO's word features. On the 44 working movies
this words-only model (ridge + GRU, +0.234) matches the model that uses all of REELMO's features
(+0.225), and the two together reach +0.272. Because it needs only subtitles, it can be applied
to any film.

**Final test on 15 movies set aside before tuning** (`reports/thor/final_test_15_movies/`).
Models were trained once on the 44 working movies and the test movies were scored once.

| Model | On the 15 test movies | On the 44 working movies |
|---|---|---|
| Asking the omni model directly, dialogue only, nothing trained | +0.082 | +0.089 (5 movies) |
| REELMO features, ridge + GRU | +0.267 | +0.225 |
| **Words only (omni model), ridge + GRU: `trained_dialogue`** | **+0.262** | +0.234 |
| Both trained models averaged | +0.309 | +0.272 |

The last row needs REELMO's own picture and sound features, which exist only for REELMO's
movies, so it cannot be applied to a new film.

"Better" in the reports has a fixed meaning, set before any result was seen: model A is better
than B only if it scores higher in clearly more than half of the held-out movies (one-sided sign
test, p < 0.05) and the bootstrap interval of the mean difference across movies excludes zero.

## Predicting a new film

Two methods, each writing one curve file (20 emotions per 30-second window):

| Method | How | Validated? |
|---|---|---|
| `trained_dialogue` | the saved words-only model applied to the film's subtitles | yes: +0.262 on the test movies |
| `zero_shot` | the omni model watches each window (picture, sound, dialogue) and rates the emotions | no: REELMO has no video to check it against |

From the repository root, `./run_film.sh <film> emotion` runs the first, and adding `--zero-shot`
runs both. By hand:

```bash
python -I scripts/predict_saved_model.py --saved ../data/models/trained_dialogue/model.npz \
    --name valkaama-2010 --srt ../data/inputs/valkaama-2010/Valkaama_Subtitles_en.srt \
    --duration 5585.96 --out-dir ../data/work/valkaama-2010/emotion
python -I scripts/export_emotion_curves.py --name valkaama-2010 --duration 5585.96 \
    --trained-dialogue ../data/work/valkaama-2010/emotion/predictions.npz \
    --out-dir ../data/work/valkaama-2010/emotion
```

The model file holds one ridge model, five GRU networks and their preprocessing, fitted on the
44 working movies, and names the language model, its revision and the settings needed to make
the same features. Prediction loads exactly that revision of `Qwen/Qwen2.5-Omni-7B` from the
local Hugging Face cache and fails if it is not there. For Valkaama it takes about 30 seconds.

## Reproducing the analyses

Download the REELMO archives into `data/raw/` (with the dataset's `README.txt`, which lists the
checksums). Each script's docstring gives its full usage; this is the order.

```bash
python -I scripts/prepare_movies.py --raw-dir data/raw --extracted-root data/extracted
python -I scripts/build_windows.py --extracted-root data/extracted --out data/processed/windows_w30.npz
python -I scripts/make_split.py --windows data/processed/windows_w30.npz --out-dir splits   # refuses to overwrite the split

# REELMO's own features, leave-one-movie-out
python -I scripts/run_baselines.py --windows data/processed/windows_w30.npz --out-dir <reports> --processed-dir <processed>
python -I scripts/run_gru.py --windows ... --baseline-predictions <processed>/baselines_lomo_predictions.npz --out-dir <reports> --processed-dir <processed>
python -I scripts/run_ensemble.py --baseline-predictions ... --gru-predictions ... --out-dir <reports>
python -I scripts/run_ridge_by_input.py --windows ... --baseline-predictions ... --out-dir <reports> --processed-dir <processed>
python -I scripts/rater_agreement.py --extracted-root data/extracted --windows ... --out-dir <reports>

# dialogue read by the omni model (GPU), then the same model scripts on the new window file
HF_HUB_OFFLINE=1 python -I scripts/build_text_windows.py --extracted-root data/extracted \
    --windows data/processed/windows_w30.npz --model Qwen/Qwen2.5-Omni-7B --layer 20 \
    --context 1536 --step 1536 --cache-dir <text folder> --out <text folder>/windows_w30.npz
python -I scripts/compare_predictions.py --targets ... --pred name=file.npz:key ... --versus <name>

# final test and the saved model
python -I scripts/run_final_test.py --part ridge|gru --windows ... --dev splits/dev_movies.txt --test splits/test_movies.txt --out ...
python -I scripts/save_words_model.py --text-windows <text folder>/windows_w30.npz --train-movies splits/dev_movies.txt \
    --model Qwen/Qwen2.5-Omni-7B --revision <commit> --layer 20 --context 1536 --step 1536 \
    --out ../data/models/trained_dialogue/model.npz
```

Pass `--movies` with the names in `splits/dev_movies.txt` to work on the 44 working movies. The
15 test movies have been scored once; a choice made after looking at those numbers cannot be
tested on them again.

## Setup and tests

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-thor.txt   # Jetson Thor, CUDA 13.2
# or requirements.txt for a CPU-only machine (the REELMO-feature analyses run on a laptop)
.venv/bin/python -m pytest
```

The ridge solver runs in 32-bit on the GPU when there is one; `--backend numpy` gives the 64-bit
CPU reference. The archives are untrusted downloads, which is why the scripts are run with
`python -I` and take every path as an argument. Tests that need the REELMO data skip themselves
when it is absent.

## Layout

```
reelmo/      loader, windows, ridge and GRU models, text features, saved model, export
scripts/     one command per analysis or prediction step
notebooks/   rater agreement; which input predicts best
reports/     results: tables, figures and logs
splits/      the 44 working movies and the 15 test movies
tests/
data/        REELMO archives and derived files (not in git)
```
