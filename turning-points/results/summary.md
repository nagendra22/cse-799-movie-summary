# Results summary

Written by hand on 2026-12-05 from the generated tables at commit `ba170fb`. If the
results are rerun, the generated files are the source of truth:
`tables/results.md`, `tables/analysis.md` and `memorisation/memorisation.md`.

All results are on the 38 test movies unless stated. Brackets are 95% intervals from
resampling movies. TA and PA are higher-is-better; D is lower-is-better.

## 1. Main table

| Method | TA | PA | D |
|---|---|---|---|
| Random scenes | 2.08 | 2.96 | 35.39 |
| Theory position | 6.47 | 8.42 | 9.95 |
| Mean gold position (leave-one-out) | 10.59 | 16.32 | 7.16 |
| Gemma 4 31b, zero-shot | 25.29 [18.58, 32.08] | 34.74 [27.37, 42.11] | 9.00 [7.33, 10.87] |
| Qwen 3.8 27b, zero-shot | 21.47 [16.43, 26.97] | 30.53 [24.74, 35.79] | 8.72 [7.31, 10.21] |
| gpt-oss 120b, zero-shot | 11.18 [7.57, 14.75] | 15.26 [11.05, 19.47] | 22.29 [19.79, 24.89] |
| GraphTP (paper) | 6.76 | 10.00 | 9.62 |
| GraphTP + audiovisual (paper) | 9.12 | 12.63 | 9.77 |

Human agreement in the original TRIPOD study was TA 35.5 and PA 56.7, measured on six
movies.

## 2. Against position guessing, on the same movies

Model minus the mean-gold-position baseline.

| Model | TA | PA | D |
|---|---|---|---|
| Gemma 4 | +14.71 [+8.77, +20.95] | +18.42 [+10.53, +26.32] | +1.83 [+0.17, +3.65] |
| Qwen 3.8 | +10.88 [+5.46, +16.76] | +14.21 [+7.37, +21.05] | +1.55 [-0.10, +3.16] |
| gpt-oss 120b | +0.59 [-4.85, +6.19] | -1.05 [-7.89, +6.32] | +15.13 [+12.12, +18.06] |

Gemma minus Qwen: TA +3.82 [-2.51, +9.66], so no supported difference between the two.

## 3. By turning point

Share of movies where the turning point was hit (PA). In brackets: the median error as a
share of the film's scenes; negative means the pick is too early.

| Method | Opportunity | Change of Plans | Point of No Return | Major Setback | Climax |
|---|---|---|---|---|---|
| Gemma 4 | 39 (0) | 21 (-3) | 13 (-12) | 34 (-4) | 66 (0) |
| Qwen 3.8 | 26 (-2) | 24 (-3) | 5 (-8) | 34 (-4) | 63 (0) |
| gpt-oss 120b | 18 (-9) | 0 (-23) | 0 (-38) | 5 (-34) | 53 (0) |
| Mean gold position | 16 (+3) | 13 (+2) | 11 (0) | 11 (-2) | 32 (-1) |

Figure: `figures/position_error.png`.

## 4. Agreement between models

Over 190 turning points. "Agreeing" means the two picks are within one scene of each other.

| Pair | Agreeing | First model's PA when agreeing | When disagreeing |
|---|---|---|---|
| Gemma and Qwen | 89 | 47% | 24% |
| Gemma and gpt-oss | 31 | 55% | 31% |
| Qwen and gpt-oss | 26 | 58% | 26% |

## 5. Memorisation checks

Title only: the model gets the film's title and scene count, with no screenplay.
Popularity: rank correlation between a film's English Wikipedia page views in 2025 and its
TA when reading.

| Model | Title only (TA) | Reading (TA) | Gain from reading | Popularity correlation |
|---|---|---|---|---|
| Gemma 4 | 8.24 [4.79, 12.13] | 25.29 | +17.06 [+10.70, +23.23] | -0.11 (p = 0.52) |
| Qwen 3.8 | 8.82 [5.82, 12.07] | 21.47 | +12.65 [+7.37, +18.49] | +0.10 (p = 0.53) |
| gpt-oss 120b | 3.24 [0.91, 6.06] | 11.18 | +7.94 [+4.28, +11.82] | +0.39 (p = 0.016) |

Every model said it knew every film. Gemma's title-only answer for *Easy A* was produced
with the model's reasoning switched off, because its reasoning did not terminate.

## 6. Valkaama (2010)

A film outside TRIPOD, predicted from its screenplay. There are no gold labels, so the
picks are unscored. Numbers are the screenplay's own scene numbers.

| Turning point | Gemma 4 | Qwen 3.8 |
|---|---|---|
| Opportunity | 6 | 6 |
| Change of Plans | 31 | 14 |
| Point of No Return | 45 | 45 |
| Major Setback | 43 | 54 |
| Climax | 55 | 55 |

## What it adds up to

- Two current local models, with no training, beat GraphTP and every position baseline on
  exact hits (TA and PA) by a wide and reliable margin.
- The gain comes from reading the screenplay, not from recalling the films: from the title
  alone no model reaches the position baseline.
- No model beats position guessing on distance. All pick too early, and Point of No Return
  is the weakest turning point.
- A larger model was not better: gpt-oss 120b scored at baseline level.
- When Gemma and Qwen agree, the hit rate roughly doubles, so agreement can serve as a
  rough confidence signal.

## Caveats

- One untuned prompt, run once per model.
- The screenplay text is the preprocessed version from the feature archive (lowercased, no
  punctuation or scene headings), not the raw screenplays.
- Whether knowing a plot helps a model while it reads is untested. That needs renamed
  characters or films the models have not seen.
- The popularity check is weak: 38 films, all fairly well known.
- Our theory-position baseline (TA 6.47) differs from the paper's (4.41). The cause is
  unconfirmed; different position percentages are the likely reason.
- Six movies score zero for Gemma. The cause has not been investigated.
