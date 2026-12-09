# Asking Qwen/Qwen2.5-Omni-7B directly for emotion ratings, dialogue only: the 15 test movies

All 15 test movies (splits/test_movies.txt), 2907 windows of 30 s. The model gets the dialogue only (the window and up to 600 words before it) and rates each emotion from 0 to 9, one emotion at a time (reelmo.zero_shot.rate); nothing is trained. The trained models' numbers are their predictions (trained on the 44 working movies only) for the same windows.

| model | mean r | bruce-almighty | carnage | children-of-men | dogman | ex-machina | extremely-loud-incredibly-close | hot-fuzz | i-tonya | pans-labyrinth | snowpiercer | the-dictator | the-lobster | the-platform | up | wolfwalkers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| asking the model directly (no training) | +0.082 | +0.108 | -0.012 | +0.136 | +0.056 | +0.059 | +0.182 | -0.004 | +0.173 | +0.046 | +0.049 | +0.072 | +0.056 | +0.129 | +0.025 | +0.156 |
| words only, trained (ridge + GRU average) | +0.262 | +0.271 | +0.209 | +0.225 | +0.288 | +0.254 | +0.259 | +0.293 | +0.321 | +0.300 | +0.179 | +0.223 | +0.213 | +0.324 | +0.265 | +0.310 |
| four-model average, trained | +0.309 | +0.240 | +0.293 | +0.237 | +0.316 | +0.306 | +0.351 | +0.354 | +0.371 | +0.370 | +0.211 | +0.253 | +0.220 | +0.364 | +0.378 | +0.370 |
| average of asking and words only, trained (ridge + GRU average) (each scaled within the movie) | +0.221 | +0.238 | +0.131 | +0.223 | +0.222 | +0.204 | +0.280 | +0.192 | +0.308 | +0.231 | +0.149 | +0.186 | +0.177 | +0.284 | +0.187 | +0.301 |

## Asking directly, by emotion

| emotion | mean r over the movies | mean rating | share of windows rated below 0.5 |
|---|---|---|---|
| tenderness | +0.20 | 1.3 | 53% |
| sadness | +0.20 | 1.5 | 21% |
| amusement | +0.19 | 2.0 | 34% |
| anguish | +0.17 | 1.0 | 47% |
| excitation | +0.13 | 2.1 | 31% |
| fear | +0.11 | 1.0 | 51% |
| anger | +0.10 | 0.7 | 60% |
| agitation | +0.09 | 1.2 | 44% |
| compassion | +0.09 | 1.4 | 47% |
| joy | +0.08 | 1.1 | 58% |
| amazement | +0.07 | 2.3 | 37% |
| confusion | +0.07 | 1.9 | 9% |
| admiration | +0.07 | 3.0 | 3% |
| relief | +0.06 | 1.2 | 55% |
| surprise | +0.05 | 2.1 | 11% |
| disgust | +0.04 | 0.4 | 67% |
| contempt | +0.03 | 0.5 | 69% |
| disappointment | +0.01 | 0.7 | 69% |
| contentment | -0.04 | 0.9 | 61% |
| embarrassment | -0.05 | 0.6 | 66% |
