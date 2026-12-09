15 movies, 2907 windows. Mean r: correlation per emotion and movie, averaged over emotions, then over movies. Error ratio: squared error divided by that of predict-the-mean.

| model | mean r | 95% interval across movies | median error ratio | movies better than predict-the-mean | against all_ridge+gru |
|---|---|---|---|---|---|
| ridge_all | +0.242 | +0.210 to +0.275 | 0.85 | 14 of 15 | **no clear difference**: higher in 4 of 15 (needs 12), -0.025 (-0.045 to -0.005) |
| gru_all | +0.235 | +0.193 to +0.275 | 0.84 | 12 of 15 | **worse**: higher in 3 of 15 (needs 12), -0.032 (-0.047 to -0.015) |
| text_ridge | +0.244 | +0.222 to +0.265 | 0.84 | 14 of 15 | **no clear difference**: higher in 4 of 15 (needs 12), -0.023 (-0.052 to +0.009) |
| text_gru | +0.205 | +0.178 to +0.230 | 0.84 | 15 of 15 | **worse**: higher in 3 of 15 (needs 12), -0.062 (-0.096 to -0.029) |
| all_ridge+gru | +0.267 | +0.230 to +0.301 | 0.85 | 14 of 15 | - |
| text_ridge+gru | +0.262 | +0.240 to +0.283 | 0.81 | 15 of 15 | **no clear difference**: higher in 7 of 15 (needs 12), -0.005 (-0.033 to +0.025) |
| four_models | +0.309 | +0.278 to +0.338 | 0.78 | 15 of 15 | **better**: higher in 14 of 15 (needs 12), +0.042 (+0.029 to +0.055) |
