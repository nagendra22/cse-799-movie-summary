# Asking Qwen/Qwen2.5-Omni-7B directly for emotion ratings: a sanity check on REELMO

5 working movies drawn at random (seed 20261205), 1031 windows of 30 s. The model gets the dialogue only (the window and up to 600 words before it) and rates each emotion from 0 to 9, one emotion at a time (reelmo.zero_shot.rate); nothing is trained. The trained models' numbers are their held-out predictions for the same windows.

| model | mean r | everything-is-illuminated | joker | little-miss-sunshine | the-gentlemen | the-kings-speech |
|---|---|---|---|---|---|---|
| asking the model directly (no training) | +0.089 | +0.166 | +0.038 | +0.071 | +0.072 | +0.098 |
| trained words-only ridge (Qwen features) | +0.236 | +0.232 | +0.229 | +0.333 | +0.168 | +0.216 |
| trained words-only GRU (Qwen features) | +0.225 | +0.195 | +0.220 | +0.252 | +0.232 | +0.227 |
| trained ridge, all REELMO inputs | +0.205 | +0.265 | +0.205 | +0.219 | +0.149 | +0.187 |
| average of asking and trained words-only ridge (Qwen features) (each scaled within the movie) | +0.210 | +0.254 | +0.173 | +0.261 | +0.158 | +0.203 |

## Asking directly, by emotion

| emotion | mean r over the movies | mean rating | share of windows rated below 0.5 |
|---|---|---|---|
| sadness | +0.30 | 1.5 | 24% |
| amusement | +0.30 | 2.2 | 25% |
| tenderness | +0.23 | 1.0 | 57% |
| amazement | +0.16 | 2.0 | 40% |
| excitation | +0.13 | 1.9 | 33% |
| anguish | +0.13 | 0.8 | 53% |
| compassion | +0.12 | 1.4 | 48% |
| joy | +0.12 | 1.1 | 58% |
| admiration | +0.08 | 3.3 | 4% |
| fear | +0.07 | 0.6 | 63% |
| anger | +0.06 | 0.6 | 60% |
| confusion | +0.06 | 2.0 | 9% |
| agitation | +0.04 | 1.1 | 48% |
| surprise | +0.04 | 1.9 | 15% |
| relief | +0.03 | 1.0 | 61% |
| embarrassment | +0.02 | 0.6 | 67% |
| disappointment | +0.01 | 0.6 | 69% |
| contentment | -0.02 | 0.9 | 62% |
| disgust | -0.03 | 0.4 | 71% |
| contempt | -0.06 | 0.5 | 70% |
