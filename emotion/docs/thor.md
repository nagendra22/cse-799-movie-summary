# Plan for the Jetson Thor

Read this first if you are working on the NVIDIA Jetson Thor. The project rules are in
`CLAUDE.md` and apply on every machine; this file adds what is specific to the Thor.

Written 2026-12-01 on the user's MacBook (M4 Pro, 48 GB), where the project was built.
Section 9 was added on the Thor on 2026-12-02 and says what has been done there; where
it disagrees with an earlier section, section 9 wins. "Measured" means the number came from a real run on the Mac. "Expected" or
"verify" means nobody has checked it on a Thor: check before you rely on it.

## 1. Your task

Make the same calculation run well on the Thor, including on its GPU, without changing
what is computed and without breaking the Mac.

Done means:

1. The unchanged code runs on the Thor's CPU and reproduces the reference results.
2. Each faster setting (32-bit, GPU) has been compared with the reference using the
   three conditions in section 6, and the user has seen the comparison.
3. A full 59-movie pass has been timed on the Thor, with the memory it needed.
4. The test suite passes on the Thor and still passes on a machine with no NVIDIA GPU.

Do not change the windows, the folds, the models, their settings, the metrics or the
judging rule. Only the emotion half of the project exists; the turning-point half has
not started and is not part of this task.

## 2. Working with the user

The user is a student who owns the project and makes the decisions. They have asked
for the following, more than once:

- Answer first, in plain language, with short tables or bullets. Explain a technical
  term the first time you use it.
- One step at a time: do one step, report briefly, then wait. Say beforehand if you
  want to add something they did not ask for.
- No new model or method without discussing it first. Their words: "Do not implement
  new thing if it does not improve, we can discuss."
- Measure before you claim. If you give an estimate, say it is an estimate. Estimates
  in this project have been wrong several times; the user noticed.

Also, beyond `CLAUDE.md`:

- numpy in 64-bit on the CPU is the reference that faster settings are checked against.
  Since 2026-12-02 the scripts run in 32-bit by default (the user's decision, see
  section 9); the reference is one option away (`--backend numpy`) and stays in the code.
- Raw tars and extracted archives are untrusted downloads. Run Python with `-I`, keep
  scripts outside the data folders, pass paths as arguments.

## 3. One repository, two machines

The Mac and the Thor share one git repository: code, tests, docs and reports. `data/`
and the Python environment are not in it.

- Pull before you start work. Commit and push only when the user asks.
- Results from the Thor go in their own folders, `reports/thor/` and
  `data/processed/thor/`. Never write into `reports/run_*_movies/` or the top level of
  `reports/`: those are the Mac's reference results.
- `scripts/run_pass.sh` writes to `reports/run_<N>_movies/`, takes movie names from
  `data/extracted/`, and calls the Mac-only `caffeinate`. Do not use it on the Thor as
  it is. Call `scripts/run_baselines.py` and `scripts/run_gru.py` directly with
  `--out-dir`, `--processed-dir` and `--movies` (their docstrings show the usage), or
  propose a change to the script to the user.
- `requirements.txt` pins the Mac's versions. If the Thor needs different builds,
  record what you installed in `requirements-thor.txt`.

Files to copy from the Mac by hand, once (they are not in git):

| File | What it is |
|---|---|
| `data/processed/windows_w30.npz` | The window file: 59 movies, 11,432 windows, 12,742 features (about 590 MB). Model runs need only this, not the raw data |
| `data/processed/baselines_lomo_predictions.npz`, `gru_lomo_predictions.npz` | 14-movie reference predictions |
| `data/processed/run_30_movies/`, `data/processed/run_59_movies/` | 30- and 59-movie reference predictions |

The matching reports, with the penalties and verdicts, are in git: top level of
`reports/` (14 movies), `reports/run_30_movies/`, `reports/run_59_movies/`. The
14-movie set is the movies named in the `movie` array of its prediction file. The
"first N movies" are the first N names in sorted order. Without `data/extracted/` the
loader's real-data tests skip themselves.

## 4. Results so far (for orientation, not to be re-derived)

| | 14 movies | 30 movies | 59 movies |
|---|---|---|---|
| Ridge, mean correlation | +0.156 | +0.203 | +0.222 |
| GRU, mean correlation | +0.179 | +0.221 | +0.237 |
| GRU better than ridge under the rule? | no clear difference (10 of 14, needs 11) | yes, at the threshold (20 of 30, needs 20) | yes, at the threshold (37 of 59, needs 37) |

The rule, fixed before any results were seen: A is better than B only if it has the
higher mean correlation in clearly more than half of the held-out movies (one-sided
sign test, p < 0.05) and the bootstrap interval of the mean difference across movies
excludes zero. Two verdicts sit exactly on the threshold, so a tiny numerical change
could flip them. Condition 3 in section 6 says what to do then.

## 5. What is known about speed (measured on the Mac)

Where the time goes:

- One ridge fit on all features with 58 training movies (11,243 rows): standardising
  0.5 s, the rows-by-rows product 2.8 s, the decomposition (`eigh` on an 11,243 x
  11,243 matrix) about 88 to 109 s. The decomposition is about 96% of the time and is
  also the memory peak (about 5 GB in that one fit).
- The decomposition keeps only about 1.3 cores busy, in 32-bit and 64-bit alike.
- Each held-out movie costs 6 fits (5 to choose the penalty, 1 final).
- 59 movies, 5 workers: baselines 7,766 s, GRU part 2,798 s. Each baseline worker
  peaked at about 6.5 GB. 30 movies, 6 workers: baselines 517 s.
- In the GRU part most time is not the network but the compression (`sequence._pca`):
  6 fits per held-out movie, each decomposing three 4,096 x 4,096 matrices to keep 16
  components. The network is too small to gain from a GPU.

What was tried:

| Idea | Outcome |
|---|---|
| Fewer copies of the feature table inside `ridge_path` | Tried and removed. Same numbers, but no gain in time or memory, because the copies were never at the peak. Do not repeat it for the numpy path |
| 32-bit with numpy | No gain. `np.linalg.eigh` computes in 64-bit whatever it is given |
| 32-bit with PyTorch on the CPU | Works. One full-size decomposition: 42 s against 88 s, peak during the step 2.2 GB against 5.0 GB |
| 64-bit with PyTorch on the CPU | Same speed as numpy; predictions agree to about 4e-15 |
| The Mac's own GPU (MPS) | Cannot run this decomposition |

What exists in the code now:

- `reelmo/solvers.py` holds everything about precision and devices: the settings
  object `Solver(backend, precision, device)` and the PyTorch version of the
  rows-by-rows ridge. `ridge_path`, `select_alpha` and `lomo_cv` take a `solver`.
- `scripts/run_baselines.py` has `--backend numpy|torch`, `--precision 64|32` and
  `--device` (for example `cuda`), and writes the setting into its report.
- `tests/test_solvers.py` compares every setting with the numpy 64-bit result. Its
  two GPU tests skip themselves without an NVIDIA GPU; on the Thor they should run.
- `scripts/check_solver.py` runs ridge with a given setting on the movies of a saved
  run and prints the time, the memory and the three conditions of section 6. It
  writes nothing. Its docstring shows the usage.
- Checked on the Mac with that script, PyTorch 32-bit on the CPU against the saved
  runs, 6 workers. All three conditions pass on both sets:

  | | 14 movies | 30 movies |
  |---|---|---|
  | Same penalty | 14 of 14 | 30 of 30 |
  | Largest move in a movie's correlation | 0.0000004 | 0.0000006 |
  | Verdicts changed | none | none |
  | Time, 32-bit against 64-bit | 9 s against 20 s | 179 s against 517 s |
  | Largest worker, 32-bit | 2.3 GB (64-bit: 4.7 GB) | 3.9 GB (64-bit: not recorded) |

Not done anywhere yet:

- Time and memory of 32-bit on all 59 movies.
- The GPU route. `--device cuda` exists but has never run.
- The compression used by the GRU (`sequence._pca`) is untouched; `run_gru.py` has no
  solver option. Its ridge control has more rows than features and always uses the
  numpy 64-bit code.

Things to keep in mind:

- The decomposition cannot be shared between folds. Each fold standardises with its
  own training rows, so each fold's matrix is different.
- 32-bit only shows at the smallest penalties (10 to 100): in one full-size fit,
  predictions moved by up to 0.013 at penalty 10, and by 0.000002 at the penalty that
  was chosen. Chosen penalties have been 100,000 to 3,162,278.
- Bit-for-bit comparisons only make sense on one machine with one maths library. The
  Thor will not reproduce the Mac's numbers to the last digit, even in 64-bit.
- Threads: the GRU folds set PyTorch's thread count. The ridge route through PyTorch
  and numpy's maths library are not limited anywhere. On the Mac that was fine. On
  Linux the usual library (OpenBLAS) lets every worker use every core unless limited.

## 6. Steps, in order, each with its check

Do one step, report, and wait for the user before the next.

**Step 0. Set up and reproduce on the CPU, changing nothing.**
Create the environment and run the tests. Run 14 movies and 30 movies with the default
setting and compare with the Mac references. Save these Thor results: they are the
reference for every exact comparison that follows on the Thor. Report timings.

**Step 1. PyTorch 32-bit on the Thor's CPU.**
`--backend torch --precision 32`, on 14 movies, then 30, with `scripts/check_solver.py`
against the Thor's own step 0 results. Judge by the three conditions.

**Step 2. The GPU.**
`--backend torch --device cuda`. Start with 64-bit and compare with the numpy 64-bit
predictions; expect agreement to at least 6 decimal places and investigate if it is
worse. Then 32-bit, judged by the three conditions. Measure time per held-out movie
and memory, and choose the worker count by measuring: there is one GPU, and CPU and
GPU share the Thor's memory, so many folds at once is probably the wrong shape.

**Step 3. The compression used by the GRU.**
Ask the user first. Moving `_pca` to another device or precision is the same kind of
change as above. Computing only the top 16 components with an iterative method is a
different calculation and needs their agreement.

**Step 4. Full 59-movie pass on the best setting.**
Report time, memory and how the results compare with the Mac's 59-movie run.

The three conditions for "a new setting is fine", agreed before any such result was seen:

1. The same ridge penalty is chosen for every held-out movie.
2. Each movie's ridge mean correlation moves by less than 0.001.
3. No verdict changes. If one flips on a near-tie, report it as a fragile verdict and
   let the user decide; do not adjust anything to restore it.

There is no agreed tolerance for the GRU's numbers across machines or precisions.
Small differences can grow during training. Report what you see and let the user
decide; do not invent a threshold after looking.

## 7. Verify on the Thor, do not assume

- Which JetPack and CUDA versions are installed, and which PyTorch build matches
  them. A generic Linux ARM wheel may install without GPU support. Confirm with
  `torch.cuda.is_available()`.
- That `torch.linalg.eigh` works on the GPU at 11,000 x 11,000 in both precisions,
  and how its speed compares with the CPU. Matrix products gain a lot from a GPU;
  this decomposition usually gains less.
- Which maths library numpy uses (`numpy.show_config()`) and how many threads each
  worker ends up with.
- That shared memory (`/dev/shm`) is large enough for the feature table.
- How much memory a process needs just to start using the GPU, before choosing a
  worker count.

## 8. Out of scope

- New models, new features, different windows, different folds or metrics.
- Tuning anything on held-out results.
- The turning-point half of the project.
- Removing the numpy or 64-bit path, or making the GPU a requirement.

## 9. Status on the Thor (2026-12-02)

Machine: JetPack 7.2.2, CUDA 13.2, Python 3.12, 14 cores, 122 GB shared by CPU and GPU.
Environment: `.venv`, built from `requirements-thor.txt` (PyTorch 2.15.0 `cu132` build;
same versions as the Mac otherwise). All tests pass, including the GPU ones.

Decision by the user on 2026-12-02: 32-bit is good enough and is now the default.
`run_baselines.py` and `run_gru.py` with no options use PyTorch, 32-bit, on the GPU if
there is one and otherwise on the CPU (`reelmo.solvers.choose`). `--backend numpy` gives
the 64-bit reference. The user cares more about speed and better results than about
agreement to many decimal places.

Steps of section 6:

| Step | State |
|---|---|
| 0. Reproduce on the CPU | Done, 14 and 30 movies. Same penalties, same verdicts; ridge agrees with the Mac to about 1e-15, GRU predictions to about 4e-7 |
| 1. PyTorch 32-bit on the CPU | Done. All three conditions pass on 14 and 30 movies |
| 2. GPU | Done for ridge. 32-bit passes all three conditions on 30 movies. 64-bit on the GPU agrees to about 1e-11 but is slower than the CPU: do not use it |
| 3. Compression used by the GRU | Done, with the user's agreement: `_pca` takes a `solver` (same full decomposition, `solvers.pca_top`), `run_gru.py` has the same options as `run_baselines.py` |
| 4. Full 59-movie pass | Done on GPU 32-bit. Same penalty in 59 of 59 movies as the Mac's run, ridge +0.222, GRU +0.237, every verdict the same (GRU against ridge: 37 of 59, needs 37) |

Time for a pass, in seconds (baselines + GRU part):

| | Thor, GPU 32-bit | Thor, numpy 64-bit | Mac, numpy 64-bit |
|---|---|---|---|
| 14 movies | 22 + 94 | 52 + 817 | 20 + 251 |
| 30 movies | 254 + 491 | 1,059 + 3,292 | 517 + 2,662 |
| 59 movies | 3,627 + 1,215 | not run | 7,766 + 2,798 |

Other measurements:

- One ridge fit at full size (11,243 rows): GPU 32-bit 16 s (2.8 GB of GPU memory), GPU
  64-bit 101 s, numpy 64-bit with all 14 threads 66 to 76 s. At the 30-movie size:
  2.2 s, 20 s and 13 s.
- Ridge on the GPU is one fit at a time: 1, 2 and 4 workers took 252, 228 and 231 s on
  30 movies. Use 2 workers.
- One GRU fold at the 30-movie size was 582 s on one thread, 84% of it in `_pca`. One
  `_pca` call: 28 s in numpy on one thread, 0.8 s on the GPU in 32-bit.
- Threads must be limited on this machine. numpy uses OpenBLAS (`OPENBLAS_NUM_THREADS`),
  PyTorch uses NVPL through OpenMP (`OMP_NUM_THREADS`). With no limit, 6 workers did not
  finish a fit in 6 minutes that takes 13 s alone. On the CPU, 14 workers with 1 thread
  each gave the most fits per minute.

What the GPU 32-bit compression does to the GRU: the compression is the same (ridge on
the compressed inputs is unchanged to four decimals), but the networks train differently.
Mean correlation went from +0.179 to +0.175 on 14 movies and from +0.221 to +0.226 on
30; one movie moved by up to 0.06; chosen epochs differ in 29 of 30 movies; no verdict
changed category. This is the size of the difference between random seeds, so a change
of about 0.005 in the GRU's mean correlation is not evidence of anything. The likely
cause is components with a flipped sign; that has not been checked. Two runs with the
same setting on the Thor give identical files.

How the passes were run (from the project root; `$MOVIES` is the list of movie names):

    OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7 .venv/bin/python -I scripts/run_baselines.py \
        --windows data/processed/windows_w30.npz --out-dir $OUT --processed-dir $PROC \
        --workers 2 --movies $MOVIES
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/run_gru.py \
        --windows data/processed/windows_w30.npz \
        --baseline-predictions $PROC/baselines_lomo_predictions.npz \
        --out-dir $OUT --processed-dir $PROC --workers 14 --movies $MOVIES

Where the Thor's results are: `reports/thor/run_<N>_movies/` (numpy 64-bit, the Thor's
own reference) and `reports/thor/gpu32/run_<N>_movies/` (GPU 32-bit), with the
predictions under the same names in `data/processed/thor/`.

Open points:

- `data/raw/` and `data/processed/` hold macOS side-files named `._<name>` from the copy.
  They are harmless, but `prepare_movies.py` reports each `._*.tar` as a skipped tar and
  exits with an error code although all 59 movies extract.
- `scripts/run_pass.sh` is still Mac-only (`caffeinate`, no thread limits, writes to the
  Mac's folders).
- The Mac ran one 14-movie pass with the new 32-bit default on 2026-12-02 (PyTorch on the
  CPU, 6 workers, results not kept): 9 s + 59 s against 20 s + 251 s in numpy 64-bit. Ridge
  chose the same penalties and no movie's mean correlation moved by more than 0.00001. The
  GRU went from +0.179 to +0.174, one movie moved by 0.085 and no verdict changed
  category: the same picture as on the Thor. The Mac's saved results in `reports/`
  (14, 30 and 59 movies) are still the numpy 64-bit ones, and `run_pass.sh` would now
  overwrite a `run_<N>_movies/` folder with 32-bit results.
- New on the Mac on 2026-12-02, in `notebooks/` (they read only small result files in
  `reports/run_59_movies/`): rater agreement (`scripts/rater_agreement.py`,
  `reelmo/agreement.py`) and ridge on picture, sound or words alone
  (`scripts/run_ridge_by_input.py`, which takes the same `--backend`, `--precision` and
  `--device` options as `run_baselines.py`).

## 10. Test set and working set (2026-12-05)

The user decided to set aside a final test set before any tuning, and to work on emotion
only in this repository (turning points live in a separate one).

- `splits/test_movies.txt`: 15 movies drawn at random by `scripts/make_split.py` (fixed
  seed, no result consulted). **Do not score anything on them** until the user asks for
  the final test; models for that test are trained on the working set only.
- `splits/dev_movies.txt`: the other 44, the working set. Every choice of model, input or
  setting is made here, still leave-one-movie-out. Pass them with `--movies`.
- The 59-movie results had already been seen, so the 15 are not perfectly untouched; the
  split protects every choice made from this date on.

Reference results on the 44 working movies, GPU 32-bit, in
`reports/thor/gpu32/dev_44_movies/` (predictions in `data/processed/thor/gpu32/dev_44_movies/`):

| model | mean r on the 44 | on all 59, for comparison |
|---|---|---|
| ridge, all inputs | +0.203 | +0.222 |
| GRU | +0.208 | +0.237 |
| ridge + GRU average | +0.225 | +0.252 |
| ridge, sound only | +0.168 | +0.185 |
| ridge, words only (GPT-3) | +0.142 | +0.151 |
| ridge, picture only | +0.096 | +0.111 |

Times: ridge 1,060 s (2 workers x 7 threads), GRU 978 s (14 workers), ridge by input 726 s.

Ridge with more rows than features (one kind of input on its own: about 4,100 columns,
8,300 rows) used to fall back to the numpy 64-bit SVD on the CPU even with `--device cuda`:
75 s per fit, and the by-input run had not finished its first input after 35 minutes.
`solvers.ridge_path_columns` now computes this case with PyTorch from the
features-by-features matrix when there are at least `MANY_FEATURES` (512) features: 1.1 s
per fit. Checked on one held-out movie (words and VGG-ish, 8,300 x 4,096): predictions
differ from the reference by less than 2e-4 at penalties from 3,162 up and only become
visible below 316, which are never chosen. Small cases (the GRU's ridge control, 69
features) still use the reference code, so the GRU results do not change.

## 11. Text features from an open language model (2026-12-05)

Why: REELMO's feature extraction cannot be reproduced for a film outside the dataset (no
extraction code; the GPT-3 embedding model is retired). Features we extract ourselves can.
The subtitles ship with REELMO, so the words input can be rebuilt without any video.

- `reelmo/subtitles.py`, `reelmo/text_features.py`, `scripts/build_text_windows.py`: the
  English subtitle cues of a movie are read by Qwen2.5-Omni-7B (already in the local
  Hugging Face cache, `HF_HOME=/home/nagendra/hf`; loads in 22 s, 18 GB) as one running
  dialogue; each cue gets the mean hidden state of its tokens at layer 20 of 28 (3,584
  numbers), cues are placed on the 1 Hz timeline (zeros where nobody speaks) and averaged
  over the same 30 s windows. The output is a window file with one block, "text", that
  `run_baselines.py` and `run_gru.py` read unchanged.
- Settings fixed before any result: layer 20; context 64 tokens (short) and 1,536 tokens
  (long) of earlier dialogue, at least. No other layer or context has been tried.
- Build time for 59 movies: 15 minutes (short), under 10 minutes (long). Features in
  `data/processed/thor/text/<setting>/`, reports in `reports/thor/text/`.
- `scripts/compare_predictions.py` compares any saved predictions with the fixed rule.

Results on the 44 working movies (`reports/thor/text/dev_44_movies_comparison.md`):

| model | mean r |
|---|---|
| words, GPT-3 features (REELMO), ridge | +0.142 |
| words, Qwen short context, ridge | +0.198 |
| words, Qwen long context, ridge | +0.217 |
| words, Qwen long context, GRU (16 components) | +0.188 |
| words, Qwen long context, ridge + GRU average | +0.234 |
| all REELMO inputs, ridge + GRU average (previous best) | +0.225 |
| Qwen long ridge + all-inputs ridge + all-inputs GRU, average | +0.265 |
| the four models above averaged (text ridge, text GRU, all-inputs ridge and GRU) | +0.272 |

Long context is better than short in 37 of 44 movies. The words-only average (+0.234,
needs only a subtitle file) shows no clear difference from the previous best (+0.225).
Not done: the 15 test movies, any new film, sound or picture features of our own.

## 12. A film that is not in REELMO: Valkaama (2026-12-05)

The film (video, English subtitles, screenplay) is in `data/new_movies/valkaama-2010/`
(not in git). It has no viewer ratings, so nothing below can be scored on it.

Two ways of getting emotion curves for it, both with Qwen2.5-Omni-7B, 30 s windows from
the start of the film (186 windows cover 5,580 of its 5,586 s):

| | words only, trained | all inputs, asked directly |
|---|---|---|
| script | `scripts/predict_new_movie.py` | `scripts/ask_ratings_new_movie.py` |
| the model gets | subtitle text | picture (2 frames/s, 504x280), sound, subtitle text |
| how | section 11 features, ridge + GRU trained on the 44 working movies | each emotion rated 0 to 9 from the probability of each digit (`reelmo/zero_shot.py`); nothing trained |
| checked against viewers | yes on REELMO: +0.23 | no |
| time for the 93-minute film | a few minutes | 5 minutes to decode once, then 28 minutes (asked twice per window: watching, and dialogue only) |

- **Decision by the user (2026-12-05): the working result for new films is the second way
  (all inputs, asked directly).** It has not been checked against viewers; that evaluation
  is to come later and needs a film that has both video and ratings (one REELMO film would do).
- Sanity check of asking on REELMO, dialogue only, 5 working movies, 1,031 windows
  (`scripts/ask_ratings_reelmo.py`, `reports/thor/zero_shot/qwen25omni7b_text/sanity_check.md`):
  asking +0.089, trained words-only ridge +0.236 on the same windows. This does not test
  asking with picture and sound.
- On Valkaama the two ways agree at +0.11 on average over the emotions (sadness +0.58,
  agitation -0.21); asking while watching and asking with dialogue only agree at +0.39.
  In the 32 windows without speech the asked ratings fall towards their lowest value.
  Reports and pictures: `reports/thor/new_movies/valkaama-2010/` (`two_curves.png` from `scripts/plot_two_curves.py`,
  `asking_vs_trained.md`, `peaks.md`).
- No library was installed. The model's Hugging Face processor needs torchvision, so the
  clip preparation is written out in `reelmo/clips.py` (checked: the model describes the
  picture correctly and transcribes the speech; with the sound blanked it hears no words).
  The Thor's ffmpeg is NVIDIA's cut-down build (no scaler, no AAC decoder); the film is
  decoded once with GStreamer (`decode_film`) into raw files in
  `data/processed/thor/new_movies/valkaama-2010/` (5 GB).
- Not tried: asking without the subtitle text, the 30B model, a film with video and ratings.

## 13. Export of emotion curves for the movie summariser (2026-12-05)

This project exports the curves; the summariser (`~/ub/movie-summarization`, its own
repository and sessions) decides how to turn them into scene scores. Nothing of the
summariser is built or changed from here.

- `scripts/export_emotion_curves.py` writes one JSON file per film and method
  (`reelmo/export.py`) to `data/processed/thor/exports/emotion/<method>/<film>.json`.
  The folder is ignored by git: the files are generated and exist only on this machine.
- Methods: `omni_all_inputs_asked` (rating 0 to 9) and `omni_words_trained` (fraction of
  viewers reporting the emotion; a few values are slightly below zero). See section 12.
- Decided with the user: all 20 curves, raw values (the consumer scales within the film),
  30 s windows, curves only, JSON.
- Format: `format_version` (1), `film`, `film_seconds`, `method`, `model`, `scale`,
  `window_seconds`, `emotions` (20 names, fixed order), `windows` (a list of
  `{"start", "end", "values"}`; seconds from the start of the film, back to back from 0,
  `values` in the order of `emotions`). The last seconds of a film that do not fill a
  window have no values (Valkaama: 5,580 to 5,585.96).

## 14. Final test on the 15 test movies (2026-12-08)

The user asked for the final test. **The 15 test movies have now been scored once; they are
no longer untouched.** Any further choice made after looking at these numbers cannot be
tested on them again.

- `scripts/run_final_test.py` (`reelmo/final_test.py`): each test movie is predicted by the
  same fold code as a held-out movie in the cross-validation, with the other 14 test movies
  removed, so every model is trained on the 44 working movies only. Settings chosen on the
  44: ridge penalty 31,623 (both input sets), GRU 50 epochs (text). No setting was changed.
- Predictions in `data/processed/thor/final_test_15_movies/`, reports in
  `reports/thor/final_test_15_movies/` (`trained_models.md`, `asked_dialogue_only/`, `log.txt`).

| model | mean r on the 15 | on the 44 |
|---|---|---|
| all REELMO inputs, ridge + GRU average | +0.267 | +0.225 |
| words only (Qwen long context), ridge + GRU average | +0.262 | +0.234 |
| the four models averaged | +0.309 | +0.272 |
| Qwen2.5-Omni-7B asked directly, dialogue only (nothing trained) | +0.082 | +0.089 (5 movies) |

- Words only against all inputs: no clear difference (higher in 7 of 15, -0.005, interval
  -0.033 to +0.025). Four models against all inputs: better (14 of 15, +0.042).
- Asking with dialogue only is far below the trained words-only model in every one of the
  15 movies; averaging the two (each scaled within the movie) gives +0.221, below the trained
  model alone. Asking took 4,800 s (1.65 s per window).
- Still not checked: asking with picture and sound (the user's working result for new films,
  section 12). REELMO has no video, so it needs a film with both video and ratings.

## 15. The words-only model saved to a file (2026-12-08)

The user asked for a trained model to run inference with. Until now `predict_new_movie.py`
refitted ridge and the GRU on every call.

- `models/omni_words_trained/model.npz` (1.0 MB; **not in git**, the user's decision, so it exists only
  on this machine and is rebuilt with `save_words_model.py`): the words-only ridge + GRU average
  fitted on the 44 working movies. This is exactly the model scored in section 14 (+0.262 on
  the 15 test movies). The file names the language model, its Hugging Face revision, layer,
  context, window length, labels, training movies, chosen settings and the code commit.
- `scripts/save_words_model.py` fits and writes it (`reelmo/saved_model.py`); 56 s.
- `scripts/predict_saved_model.py --saved ... --srt ... --duration ...` predicts a film from
  its subtitle file; nothing is trained. Valkaama: 26 s in all (20 s loading the language
  model, 4 s reading 705 cues, 0.3 s predicting).
- Checked: read back from the file, it reproduces the final-test predictions of the 15 movies
  (ridge within 9e-6, GRU exactly, mean r +0.2623 both ways) and the earlier Valkaama curves
  (within 6e-6). The ridge weights are solved in 64-bit, hence the tiny ridge difference.
- Needs: this repository, `requirements-thor.txt`, Qwen2.5-Omni-7B at revision `ae9e1690` in
  the local Hugging Face cache, and a GPU for the language model (18 GB).
- Decided by the user: the 44-movie model is the one to use; no model fitted on all 59.
  The file is not published anywhere.
