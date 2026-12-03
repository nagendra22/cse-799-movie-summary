# Zero-shot results: breakdowns

Built by `python3 -m tp.analysis` from the saved results. All values are percentages over the 38 test movies.

## PA by turning point

PA: share of movies where the turning point was hit.

| Method | Opportunity | Change of Plans | Point of No Return | Major Setback | Climax |
|---|---|---|---|---|---|
| gemma4:31b | 39.47 | 21.05 | 13.16 | 34.21 | 65.79 |
| qwen3.8:27b | 26.32 | 23.68 | 5.26 | 34.21 | 63.16 |
| gpt-oss:120b | 18.42 | 0.00 | 0.00 | 5.26 | 52.63 |
| Theory position | 18.42 | 5.26 | 0.00 | 5.26 | 13.16 |
| Mean gold position (leave-one-out) | 15.79 | 13.16 | 10.53 | 10.53 | 31.58 |

## D by turning point

D: lower is better.

| Method | Opportunity | Change of Plans | Point of No Return | Major Setback | Climax |
|---|---|---|---|---|---|
| gemma4:31b | 5.54 | 10.49 | 19.01 | 9.17 | 0.78 |
| qwen3.8:27b | 6.48 | 9.22 | 16.89 | 9.97 | 1.03 |
| gpt-oss:120b | 10.95 | 22.64 | 37.61 | 35.84 | 4.43 |
| Theory position | 6.96 | 11.32 | 16.96 | 11.88 | 2.65 |
| Mean gold position (leave-one-out) | 7.33 | 9.88 | 10.97 | 6.57 | 1.07 |

## Median signed gap by turning point

Pick minus nearest gold scene, as a share of the movie's scenes. Negative means the pick is too early.

| Method | Opportunity | Change of Plans | Point of No Return | Major Setback | Climax |
|---|---|---|---|---|---|
| gemma4:31b | +0.0 | -2.8 | -11.5 | -3.8 | +0.0 |
| qwen3.8:27b | -1.8 | -2.8 | -7.5 | -4.2 | +0.0 |
| gpt-oss:120b | -9.2 | -22.5 | -37.6 | -34.2 | +0.0 |
| Theory position | -1.9 | -6.5 | -15.8 | -13.3 | -3.7 |
| Mean gold position (leave-one-out) | +2.7 | +1.7 | -0.3 | -1.7 | -0.7 |

## Paired differences

Method minus reference, with a 95% bootstrap interval from resampling movies; both are scored on the same resampled movies. An interval that excludes zero is a difference these 38 movies support. The last column counts movies where the method is better / tied / worse.

| Method | Reference | Metric | Difference | Movies |
|---|---|---|---|---|
| gemma4:31b | Theory position | TA | +18.82 [+10.81, +26.20] | 27 / 7 / 4 |
| gemma4:31b | Theory position | PA | +26.32 [+17.37, +34.21] | 27 / 7 / 4 |
| gemma4:31b | Theory position | D | -0.95 [-2.51, +0.65] | 23 / 1 / 14 |
| gemma4:31b | Mean gold position (leave-one-out) | TA | +14.71 [+8.77, +20.95] | 25 / 9 / 4 |
| gemma4:31b | Mean gold position (leave-one-out) | PA | +18.42 [+10.53, +26.32] | 23 / 11 / 4 |
| gemma4:31b | Mean gold position (leave-one-out) | D | +1.83 [+0.17, +3.65] | 14 / 0 / 24 |
| qwen3.8:27b | Theory position | TA | +15.00 [+8.98, +21.20] | 28 / 6 / 4 |
| qwen3.8:27b | Theory position | PA | +22.11 [+15.26, +28.95] | 27 / 8 / 3 |
| qwen3.8:27b | Theory position | D | -1.24 [-2.99, +0.45] | 23 / 0 / 15 |
| qwen3.8:27b | Mean gold position (leave-one-out) | TA | +10.88 [+5.46, +16.76] | 23 / 9 / 6 |
| qwen3.8:27b | Mean gold position (leave-one-out) | PA | +14.21 [+7.37, +21.05] | 22 / 10 / 6 |
| qwen3.8:27b | Mean gold position (leave-one-out) | D | +1.55 [-0.10, +3.16] | 14 / 0 / 24 |
| gpt-oss:120b | Theory position | TA | +4.71 [+0.59, +8.89] | 17 / 16 / 5 |
| gpt-oss:120b | Theory position | PA | +6.84 [+1.58, +12.11] | 17 / 16 / 5 |
| gpt-oss:120b | Theory position | D | +12.34 [+9.80, +15.01] | 3 / 0 / 35 |
| gpt-oss:120b | Mean gold position (leave-one-out) | TA | +0.59 [-4.85, +6.19] | 12 / 12 / 14 |
| gpt-oss:120b | Mean gold position (leave-one-out) | PA | -1.05 [-7.89, +6.32] | 12 / 12 / 14 |
| gpt-oss:120b | Mean gold position (leave-one-out) | D | +15.13 [+12.12, +18.06] | 4 / 0 / 34 |
| gemma4:31b | qwen3.8:27b | TA | +3.82 [-2.51, +9.66] | 14 / 17 / 7 |
| gemma4:31b | qwen3.8:27b | PA | +4.21 [-4.21, +11.58] | 14 / 17 / 7 |
| gemma4:31b | qwen3.8:27b | D | +0.28 [-1.40, +2.16] | 20 / 2 / 16 |
| gemma4:31b | gpt-oss:120b | TA | +14.12 [+7.37, +20.66] | 26 / 6 / 6 |
| gemma4:31b | gpt-oss:120b | PA | +19.47 [+10.53, +27.37] | 26 / 7 / 5 |
| gemma4:31b | gpt-oss:120b | D | -13.29 [-16.15, -10.35] | 33 / 0 / 5 |
| qwen3.8:27b | gpt-oss:120b | TA | +10.29 [+5.20, +15.69] | 22 / 12 / 4 |
| qwen3.8:27b | gpt-oss:120b | PA | +15.26 [+8.95, +21.58] | 21 / 15 / 2 |
| qwen3.8:27b | gpt-oss:120b | D | -13.57 [-16.28, -10.98] | 35 / 0 / 3 |

## Agreement between models

Over 190 turning points. The last two columns give the first model's PA on the turning points where the two picks are within one scene of each other, and on the rest.

| Model A | Model B | Same scene | Within one scene | Mean gap | Agreeing TPs | PA of A, agreeing | PA of A, disagreeing |
|---|---|---|---|---|---|---|---|
| gemma4:31b | qwen3.8:27b | 42.63 | 46.84 | 6.52 | 89 | 47.19 | 23.76 |
| gemma4:31b | gpt-oss:120b | 12.63 | 16.32 | 19.02 | 31 | 54.84 | 30.82 |
| qwen3.8:27b | gpt-oss:120b | 10.0 | 13.68 | 19.45 | 26 | 57.69 | 26.22 |

## Hardest and easiest movies for gemma4:31b

| Movie | Scenes | TA | PA | D |
|---|---|---|---|---|
| Crazy, Stupid, Love | 86 | 0.0 | 0 | 17.91 |
| Arbitrage (film) | 110 | 0.0 | 0 | 16.00 |
| American Gangster (film) | 299 | 0.0 | 0 | 15.79 |
| Panic Room | 167 | 0.0 | 0 | 14.97 |
| Moon (film) | 145 | 0.0 | 0 | 14.07 |
| American Beauty (film) | 162 | 0.0 | 0 | 11.36 |
| Heat (1995 film) | 245 | 5.9 | 20 | 8.49 |
| Total Recall (1990 film) | 163 | 6.2 | 20 | 8.10 |
| The Tourist (2010 film) | 134 | 42.9 | 60 | 0.75 |
| One Eight Seven | 149 | 44.4 | 40 | 6.98 |
| The Back-up Plan | 132 | 44.4 | 40 | 3.94 |
| The Crying Game | 103 | 55.6 | 80 | 2.52 |
| Unforgiven | 106 | 57.1 | 60 | 9.62 |
| The Thing (1982 film) | 177 | 66.7 | 60 | 4.86 |
| The Breakfast Club | 42 | 66.7 | 80 | 1.43 |
| Juno (film) | 115 | 70.0 | 80 | 0.35 |
