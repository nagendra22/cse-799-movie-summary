# Plan for the Jetson Thor

Read this first if you are working on the NVIDIA Jetson Thor. The project rules are in
`CLAUDE.md` and apply on every machine; this file adds what is specific to the Thor.

Last updated 2026-12-01 from the user's MacBook (M4 Pro, 48 GB), where the project was
built. "Measured" means the number came from a real run on the Mac. "Expected" or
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

- numpy in 64-bit on the CPU is the reference and stays the default. Anything faster
  is an option that is switched on.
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
