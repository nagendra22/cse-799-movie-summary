# Memorisation checks

Built by `python3 -m tp.memorisation` on the 38 test movies. A model's rows cover the movies for which it gave a usable answer.

## Closed book against reading the screenplay

Closed book: the model gets the title and the scene count only. Difference is reading minus closed book, with a 95% bootstrap interval from resampling movies. The last column is the rank correlation, across movies, between the closed-book score and the reading score.

| Model | Movies | Metric | Closed book | Reading | Difference | Per-movie correlation (p) |
|---|---|---|---|---|---|---|
| gemma4:31b | 38 | TA | 8.24 | 25.29 | +17.06 [+10.70, +23.23] | +0.24 (0.145) |
| gemma4:31b | 38 | PA | 11.58 | 34.74 | +23.16 [+15.79, +30.53] | +0.22 (0.182) |
| gemma4:31b | 38 | D | 9.31 | 9.00 | -0.31 [-1.86, +1.30] | +0.49 (0.002) |
| qwen3.8:27b | 38 | TA | 8.82 | 21.47 | +12.65 [+7.37, +18.49] | +0.08 (0.617) |
| qwen3.8:27b | 38 | PA | 13.68 | 30.53 | +16.84 [+10.00, +23.68] | +0.09 (0.581) |
| qwen3.8:27b | 38 | D | 9.68 | 8.72 | -0.96 [-2.67, +0.80] | +0.24 (0.150) |
| gpt-oss:120b | 38 | TA | 3.24 | 11.18 | +7.94 [+4.28, +11.82] | +0.30 (0.065) |
| gpt-oss:120b | 38 | PA | 4.21 | 15.26 | +11.05 [+6.84, +15.26] | +0.33 (0.039) |
| gpt-oss:120b | 38 | D | 14.81 | 22.29 | +7.48 [+4.40, +10.59] | +0.14 (0.384) |

Films each model said it knew: gemma4:31b 38, qwen3.8:27b 38, gpt-oss:120b 38.

## Popularity

Rank correlation across movies between English Wikipedia page views in 2025 and the movie's score, with a permutation p-value. For TA and PA a positive value means better-known films score higher; for D a negative value does.

| Setting | Model | Metric | Movies | Spearman | p |
|---|---|---|---|---|---|
| reading | gemma4:31b | TA | 38 | -0.11 | 0.515 |
| reading | gemma4:31b | PA | 38 | -0.10 | 0.558 |
| reading | gemma4:31b | D | 38 | +0.06 | 0.705 |
| reading | qwen3.8:27b | TA | 38 | +0.10 | 0.534 |
| reading | qwen3.8:27b | PA | 38 | +0.10 | 0.541 |
| reading | qwen3.8:27b | D | 38 | +0.17 | 0.317 |
| reading | gpt-oss:120b | TA | 38 | +0.39 | 0.016 |
| reading | gpt-oss:120b | PA | 38 | +0.36 | 0.024 |
| reading | gpt-oss:120b | D | 38 | -0.18 | 0.264 |
| closed book | gemma4:31b | TA | 38 | +0.03 | 0.883 |
| closed book | gemma4:31b | PA | 38 | +0.05 | 0.762 |
| closed book | gemma4:31b | D | 38 | +0.16 | 0.326 |
| closed book | qwen3.8:27b | TA | 38 | -0.13 | 0.446 |
| closed book | qwen3.8:27b | PA | 38 | -0.11 | 0.524 |
| closed book | qwen3.8:27b | D | 38 | +0.19 | 0.250 |
| closed book | gpt-oss:120b | TA | 38 | +0.15 | 0.390 |
| closed book | gpt-oss:120b | PA | 38 | +0.12 | 0.471 |
| closed book | gpt-oss:120b | D | 38 | +0.31 | 0.059 |
