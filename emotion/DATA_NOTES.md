# REELMO data notes

The file-by-file detail is based mainly on one movie, `10-cloverfield-lane`, extracted to
`data/extracted/10-cloverfield-lane/`. The updates below were added as more movies arrived;
**the 59-movie update is the current state** and wins where an older line disagrees.

**Update 2026-12-01 (loader work).** `school-of-rock` and `the-kings-speech` are now extracted
too and load through `reelmo/loader.py`. What that changed in these notes:

- `subject-avg` is **not** on the same scale in every movie (see "What the ratings are").
- `data/raw/README.txt` exists and was missed in the first pass. It gives the official English
  label names and MD5 sums; all three tars match their MD5.
- Same layout, 4 runs, 1 Hz, 10 raters, rater values {0, 50, 100}, no NaN/inf, and the same
  start-of-run blank period in all three movies.

**Update 2026-12-01 (14 movies).** 14 tars are now in `data/raw/`, all match their MD5 and are
extracted by `scripts/prepare_movies.py`. All 14 load through `reelmo/loader.py`. What differs
from the first three movies:

- **Runs vary from 3 to 5** (not always 4): `borat` and `carnage` have 3, `about-time` has 5.
- **A few seconds have NaN features.** In `500-days-of-summer` the global visual features are
  NaN in the last 2 seconds of run 03 (timeline seconds 4237 and 4238, all 5 columns). They fall
  in the partial window that is dropped at the end of the run, so the 30 s windows are finite.
  `make_windows` raises if a NaN ever falls inside a window.
- **Some raters have no `plot/` texts**, which is why the file count differs between movies.
- **The same rater IDs appear in several movies.** Holding out a movie does not hold out its raters.
- Unchanged in all 14: 1 Hz, 10 raters per movie, none excluded, rater values {0, 50, 100}, same
  20 labels in the same order, and `subject-avg` = count of raters / largest count in that movie.

**Update 2026-12-01 (59 movies).** 59 of the 60 tars are now in `data/raw/` (`jojo-rabbit` is
not downloaded). All 59 match their MD5, are extracted, and load through `reelmo/loader.py`.
Checked on all 59 unless a line says otherwise. What is new compared with the 14-movie update:

- **Runs vary from 3 to 6.** 41 movies have 4 runs, 12 have 5, 5 have 3 (`borat`, `carnage`,
  `elephant`, `monkey-kingdom`, `the-dictator`) and `midsommar` has 6.
- **Length varies a lot:** 4,291 s (`carnage`) to 8,545 s (`midsommar`). In total 353,865 s
  (98.3 hours) and 11,432 windows of 30 s.
- **NaN features in four movies, always the same pattern:** all 5 global visual columns are NaN
  in the last 2 seconds of one run: `500-days-of-summer` (run 03), `soul` (run 02),
  `the-hangover` (run 04), `the-killing-of-a-sacred-deer` (run 02). No other block has NaN or
  inf. All of them fall in the partial window dropped at the end of the run; the window cache
  has no NaN or inf.
- **Excluded raters exist, and they have no data files.** Six movies list extra raters with
  `excluded = y` in `participants.tsv` and a reason in `notes` ("data are not available due to a
  technical issue", "participant voluntarily dropped out", "participant felt asleep"):
  `oldboy` (4), `extremely-loud-incredibly-close`, `funny-games`, `isle-of-dogs`,
  `swiss-army-man`, `the-platform` (1 each). None of them has a rating folder or a plot text.
  **Every movie has exactly 10 rating folders**, so using every folder (as the loader does) is right.
- **Rater IDs do not always match between `participants.tsv` and the folder names.** In
  `ex-machina` and `the-intouchables` one ID differs, in `the-lobster` two differ (some by a single
  character, which looks like a typo). The loader uses the folder names and never joins on
  `participants.tsv`. Anything that joins ratings to rater demographics would need to handle this.
- **`subject-avg` is scaled differently in most movies.** The largest number of raters agreeing
  anywhere in a movie is 10 in 26 movies, 9 in 24, 8 in 8 and 7 in 1. `subject-avg` equals
  count / that number exactly in all 59. This is why the loader's default target is the plain
  fraction of the 10 raters.
- **Raters are shared widely.** 115 distinct rater folders cover the 59 movies. 26 raters rated
  one movie only; one rated 25. Every movie shares at least one rater with another movie, so
  holding out a movie never holds out its raters.
- **Plot texts:** 55 movies have them for all 10 raters, 3 movies for 9, 1 movie for 8.
- **`participants.tsv` has trailing blank rows** in 33 of the 59 movies (1 to 4 rows).
- **Most emotions are rare.** Mean target over all windows: amusement 0.17, embarrassment 0.15,
  agitation 0.15, anguish 0.13, confusion 0.11, sadness 0.10, tenderness 0.09, compassion 0.06,
  surprise 0.06. The other 11 labels are below 0.04 (lowest: relief 0.02).
- Unchanged in all 59: 1 Hz, rater values {0, 50, 100}, the same 20 labels in every emotion
  file, same number of samples in every modality within a run.
- **Not re-checked beyond the first movies:** the start-of-run blank period, the off-by-one
  sample counts against `movies.tsv`, and the value ranges of the feature files.

| movie | runs | seconds | 30 s windows |
|---|---|---|---|
| 10-cloverfield-lane | 4 | 5826 | 189 |
| 500-days-of-summer | 4 | 5437 | 175 |
| about-time | 5 | 6999 | 225 |
| african-cats | 4 | 5322 | 171 |
| american-pie | 4 | 5492 | 176 |
| autumn-in-new-york | 4 | 5877 | 190 |
| bad-tales | 4 | 5710 | 183 |
| borat | 3 | 4841 | 157 |
| borat-II | 4 | 5420 | 174 |
| bruce-almighty | 4 | 5527 | 178 |
| carnage | 3 | 4291 | 139 |
| children-of-men | 4 | 6003 | 194 |
| dallas-buyers-club | 4 | 6694 | 217 |
| deadpool | 4 | 6199 | 201 |
| dogman | 4 | 5797 | 188 |
| due-date | 4 | 5372 | 173 |
| elephant | 3 | 4700 | 153 |
| everything-is-illuminated | 4 | 5862 | 189 |
| ex-machina | 4 | 6113 | 197 |
| extremely-loud-incredibly-close | 5 | 7330 | 237 |
| funny-games | 4 | 6355 | 206 |
| hachi-a-dogs-tale | 4 | 5103 | 165 |
| hot-fuzz | 5 | 6938 | 224 |
| i-tonya | 5 | 6739 | 218 |
| isle-of-dogs | 4 | 5720 | 185 |
| joker | 5 | 6943 | 225 |
| kingsman | 5 | 7278 | 235 |
| klaus | 4 | 5396 | 174 |
| little-miss-sunshine | 4 | 5822 | 189 |
| lost-in-translation | 4 | 5749 | 186 |
| mama | 4 | 5490 | 177 |
| masterminds | 4 | 5202 | 167 |
| meet-the-parents | 4 | 6200 | 201 |
| midsommar | 6 | 8545 | 276 |
| monkey-kingdom | 3 | 4824 | 156 |
| oldboy | 5 | 7037 | 228 |
| pans-labyrinth | 5 | 6712 | 215 |
| school-of-rock | 4 | 6267 | 203 |
| shaun-of-the-dead | 4 | 5613 | 181 |
| snowpiercer | 5 | 7190 | 232 |
| soul | 4 | 5404 | 174 |
| swiss-army-man | 4 | 5486 | 177 |
| the-40-year-old-virgin | 5 | 7725 | 250 |
| the-cabin-in-the-woods | 4 | 5380 | 174 |
| the-dictator | 3 | 4464 | 144 |
| the-father | 4 | 5551 | 179 |
| the-gentlemen | 4 | 6491 | 210 |
| the-hangover | 4 | 5865 | 190 |
| the-intouchables | 4 | 6494 | 210 |
| the-killing-of-a-sacred-deer | 5 | 6986 | 226 |
| the-kings-speech | 4 | 6711 | 218 |
| the-lobster | 4 | 6585 | 214 |
| the-platform | 4 | 5383 | 173 |
| the-wind-rises | 5 | 7371 | 238 |
| three-billboards-outside-ebbing-missouri | 4 | 6610 | 215 |
| toc-toc | 4 | 5514 | 178 |
| up | 4 | 5181 | 167 |
| wolfwalkers | 4 | 5769 | 187 |
| zoolander | 4 | 4960 | 159 |

Windows: 30 s, first 30 s of each run dropped, partial window at the end of a run dropped
(11,432 in total over 59 movies, 12,742 feature columns, cached in
`data/processed/windows_w30.npz` by `scripts/build_windows.py`).

The sections below describe the files in detail using the first movie, `10-cloverfield-lane`:

- Script: `scripts/inspect_movie.py`
- Full output: `reports/inspect_10-cloverfield-lane.txt`
- Figure: `reports/figures/10-cloverfield-lane_group-avg-emotions.png`
- Re-run: `.venv/bin/python -I scripts/inspect_movie.py --movie-dir data/extracted/10-cloverfield-lane/REELMO/10-cloverfield-lane --out-dir reports`

## Where the documentation is

`data/raw/README.txt` is the Figshare description: a one-paragraph overview, the 20 emotion
names in English, and MD5 sums for the 60 tars. Each tar also contains the same `REELMO/README`
and three dataset-level TSVs. Neither README describes what is inside the HDF5 files, so
**every "meaning" below is inferred from dataset names, shapes and values**.

## Files (97 in the tar: 64 HDF5, 8 SRT, 4 TSV, 21 plain text)

| Path under `REELMO/` | Format | Content |
|---|---|---|
| `README` | text | study overview |
| `movies.tsv` | TSV | 60 movies: title, year, genres, length, fps, duration of each run |
| `dataset-description.tsv` | TSV | 161 participant rows: demographics, questionnaire scores |
| `participant-movie-watchlist.tsv` | TSV | 160 participant rows × movie 0/1 matrix |
| `<movie>/participants.tsv` | TSV | the raters of this movie: mood, PANAS, liking rating, `excluded` flag, notes (all `n` here; six other movies also list excluded raters, who have no data files) |
| `<movie>/emotion-features/<rater-id>/…_run-0N_emotion-features.h5` | HDF5 | one rater's ratings for one run (10 raters × 4 runs here; 3 to 6 runs in other movies) |
| `<movie>/emotion-features/subject-avg/…_run-0N_emotion-features.h5` | HDF5 | group average for one run |
| `<movie>/visual-features/…_run-0N_vgg19-fc6.h5`, `…_global-visual.h5` | HDF5 | visual features |
| `<movie>/acoustic-features/…_run-0N_vggish-fc1.h5`, `…_power-spectrum.h5` | HDF5 | audio features |
| `<movie>/semantic-features/…_run-0N_gpt3.h5` | HDF5 | dialogue embeddings |
| `<movie>/subtitles/…_run-0N_subtitles-{eng,ita}.srt` | SRT | subtitles per run |
| `<movie>/plot/<rater-id>/…_plot-{eng,ita}.txt` | text | each rater's written plot summary |

## Arrays (T = samples in the run; time is always axis 0)

| File | Dataset | Shape, dtype | Meaning (inferred) |
|---|---|---|---|
| emotion | `Ratings` | (T, 20) float32 | one column per emotion label |
| emotion | `TaggingCategories` | (20, 1) string | label of each `Ratings` column |
| emotion | `RatingsSamplingFrequency` | (1, 1) float64 | 1.0 Hz |
| emotion | `Subject`, `Movie` | (1, 1) string | rater id or `subject-avg`; movie id |
| vgg19-fc6 | `fc6` | (T, 4096) float32 | VGG-19 fc6 activations of frames |
| global-visual | `lightness`, `contrast`, `chroma`, `hue` | (T, 1) float32 each | whole-frame colour statistics |
| vggish-fc1 | `fc1` | (T, 4096) float32 | VGG-ish first dense layer on audio |
| power-spectrum | `power` | (T, 449) float32 | audio power per frequency band |
| power-spectrum | `frequency_bands` | (449, 1) float32 | band frequency in Hz |
| gpt3 | `gpt3` | (T, 4096) float32 | GPT-3 embedding of the English dialogue |
| gpt3 | `subtitles` | (T, 1) string | subtitle text at that second, `''` if none |
| all feature files | `SamplingFrequency` | (1, 1) float64 | 1.0 Hz |

No NaN or infinite values in any HDF5 file of this movie. This is not true of every movie:
four movies have 2 seconds of NaN global visual features at the end of one run (see the
59-movie update above).

## Runs and time resolution

Everything is sampled at **1 Hz** (stated in each file, and samples ÷ run seconds ≈ 1.000).
The movie is split into **4 runs**, and all six modalities have identical T within a run.

| | run 01 | run 02 | run 03 | run 04 | total |
|---|---|---|---|---|---|
| samples (all modalities) | 1414 | 1260 | 1424 | 1728 | 5826 (97.1 min) |
| `movies.tsv` duration (s) | 1413 | 1259 | 1424 | 1727 | 5823 |

The other two movies (samples per run, with the `movies.tsv` duration in brackets):
`school-of-rock` 1242 (1241), 1691 (1691), 1688 (1688), 1646 (1645), total 6267;
`the-kings-speech` 1737 (1737), 1611 (1610), 1653 (1652), 1710 (1710), total 6711.

Subtitle timestamps restart at each run. In run 01 the first `.srt` cue starts at 220.3 s
and subtitle text first appears at sample 220 of the gpt3 file, so features are aligned to
run-relative seconds.

## The 20 emotion labels

Column order is identical in all emotion files of the first 14 movies. For all 59 the loader
checks that every file has these 20 labels and orders the columns by name. The HDF5 files store the
labels in Italian only. The English names below are the ones in `data/raw/README.txt`, which
lists them in the same order as the columns. Five differ from my first-pass translations
(excitement, wonder, satisfaction, perplexity, discomfort), which are still what the figure
and `scripts/inspect_movie.py` show.

| col | label | English | col | label | English |
|---|---|---|---|---|---|
| 0 | AMMIRAZIONE | admiration | 10 | SORPRESA | surprise |
| 1 | DIVERTIMENTO | amusement | 11 | AGITAZIONE | agitation |
| 2 | ECCITAZIONE | excitation | 12 | ANGOSCIA | anguish |
| 3 | GIOIA | joy | 13 | DELUSIONE | disappointment |
| 4 | MERAVIGLIA | amazement | 14 | DISAGIO | embarrassment |
| 5 | SODDISFAZIONE | contentment | 15 | DISGUSTO | disgust |
| 6 | SOLLIEVO | relief | 16 | DISPREZZO | contempt |
| 7 | TENEREZZA | tenderness | 17 | PAURA | fear |
| 8 | COMPASSIONE | compassion | 18 | RABBIA | anger |
| 9 | PERPLESSITA | confusion | 19 | TRISTEZZA | sadness |

## What the ratings are

- Each rater's `Ratings` take only three values: **0, 50, 100**. Of the non-zero cells,
  52.5% are 50 and 47.5% are 100. Several labels can be on at once.
- `subject-avg` is **the number of raters with rating > 0, divided by the largest such number
  reached anywhere in that movie** (exact in all 59 movies, max difference 0.000000). In
  10 Cloverfield Lane all 10 raters agree at some point, so it equals the fraction of raters
  (multiples of 0.1). In 33 of the 59 movies fewer than 10 ever agree (9 in 24 movies, 8 in 8,
  7 in 1), so there 1.0 means 9, 8 or 7 raters. It is not a mean of intensities, so the 50 vs
  100 distinction is dropped.
- Because of that per-movie scaling, the loader's default target is the plain fraction of
  raters with rating > 0, recomputed from the per-rater files (`target="rater-fraction"`).
  `target="subject-avg"` returns the files as shipped.
- This movie is dominated by agitation (mean 0.44), anguish (0.30), perplexity (0.26),
  discomfort (0.21) and fear (0.21). Thirteen of the 20 labels have a mean below 0.05.
- Raters differ a lot: the share of seconds with no label selected ranges from 2.3% to 62.7%.

## Ambiguous or unverified

1. **Rating scale.** The README does not say what 50 and 100 mean (presumably two intensity
   levels). Whether to model the group fraction, the mean intensity, or per-rater values is open.
2. **Start-of-run reset.** In the first 30 s of every run almost nothing is selected
   (0.00 to 0.29 labels on average, against 1.6 to 2.5 for the rest of the run). The curves
   drop to zero at each run boundary, which looks like raters starting each run from a blank
   state, not a real change in emotion. This will matter for both tasks.
3. **Off-by-one sample counts.** Runs 01, 02 and 04 have one more sample than the
   `movies.tsv` duration; run 03 matches. Run durations sum to 1:37:03 while `exp-duration` says 1:37:04.
   The other two movies show the same thing: each run has either the listed number of samples or one more.
4. **What was cut.** The film is listed as 105 min but the runs cover 97 min. I assume
   credits are trimmed and that runs are contiguous, but nothing in the files confirms either.
5. **GPT-3 features.** Rows are all zeros whenever there is no dialogue (50% to 80% of each
   run). The embedding model is not named (4096 dims). Subtitle strings in the HDF5 have
   doubled apostrophes (`don''t`).
6. **Power spectrum.** Bands are stored in descending order, 15025 Hz down to 17 Hz, about
   33.5 Hz apart (checked on run 01). Values run from about −183 to −25, which looks like dB; units are not documented.
7. **Global visual features.** Lightness, contrast and chroma are tiny (max about 0.01) with
   unknown normalisation. Hue spans −π to π, so it is circular.
8. **Value ranges** in the report come from run 01 of each file kind. Shapes, sampling
   rate and finiteness were checked on all runs.
9. **No turning-point annotations.** Neither the movie folder nor the dataset-level TSVs
   contain them. They will have to come from another source or be annotated.
10. **59 of the 60 movies are on disk** (`jojo-rabbit` is missing), so cross-validation across
    movies means 59 folds. A difference between models of about 0.015 in correlation now passes
    the pre-agreed rule, but only at its threshold (see `reports/run_59_movies/gru_vs_baselines.md`).
11. **Participant counts disagree.** The README says 152 participants; `dataset-description.tsv`
    has 161 rows and the watchlist has 160. The 59 movies on disk have 115 distinct rater
    folders. Not investigated further.
12. **`participants.tsv` is not a clean list of the raters.** 33 movies have trailing blank
    rows, six list excluded raters who have no data, and three have rater IDs that do not match
    the folder names (see the 59-movie update). The loader uses every rater folder it finds and
    does not read this file.
13. **Why the last 2 seconds of a run are sometimes NaN** in the global visual features (four
    movies) is not documented. They never reach a window.
