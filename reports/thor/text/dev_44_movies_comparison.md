44 movies, 8525 windows. Mean r: correlation per emotion and movie, averaged over emotions, then over movies. Error ratio: squared error divided by that of predict-the-mean.

| model | mean r | 95% interval across movies | median error ratio | movies better than predict-the-mean | against ridge+gru |
|---|---|---|---|---|---|
| words_gpt3 | +0.142 | +0.132 to +0.151 | 0.95 | 41 of 44 | **worse**: higher in 1 of 44 (needs 28), -0.084 (-0.098 to -0.071) |
| text_short | +0.198 | +0.185 to +0.212 | 0.89 | 41 of 44 | **worse**: higher in 11 of 44 (needs 28), -0.027 (-0.041 to -0.014) |
| text_short_gru | +0.180 | +0.162 to +0.197 | 0.87 | 40 of 44 | **worse**: higher in 10 of 44 (needs 28), -0.046 (-0.066 to -0.025) |
| text_long | +0.217 | +0.204 to +0.231 | 0.86 | 41 of 44 | **no clear difference**: higher in 21 of 44 (needs 28), -0.008 (-0.023 to +0.007) |
| text_long_gru | +0.188 | +0.172 to +0.205 | 0.87 | 37 of 44 | **worse**: higher in 12 of 44 (needs 28), -0.037 (-0.057 to -0.018) |
| sound | +0.168 | +0.152 to +0.184 | 0.89 | 38 of 44 | **worse**: higher in 1 of 44 (needs 28), -0.057 (-0.065 to -0.050) |
| ridge_all | +0.203 | +0.186 to +0.218 | 0.86 | 42 of 44 | **worse**: higher in 6 of 44 (needs 28), -0.023 (-0.028 to -0.017) |
| gru_all | +0.208 | +0.192 to +0.223 | 0.86 | 37 of 44 | **worse**: higher in 9 of 44 (needs 28), -0.018 (-0.024 to -0.012) |
| text_short_ridge+gru | +0.219 | +0.204 to +0.234 | 0.85 | 42 of 44 | **no clear difference**: higher in 22 of 44 (needs 28), -0.007 (-0.022 to +0.009) |
| text_long_ridge+gru | +0.234 | +0.220 to +0.249 | 0.83 | 41 of 44 | **no clear difference**: higher in 26 of 44 (needs 28), +0.009 (-0.007 to +0.024) |
| ridge+gru | +0.225 | +0.210 to +0.241 | 0.83 | 41 of 44 | - |
| text_long+ridge+gru | +0.265 | +0.250 to +0.281 | 0.80 | 44 of 44 | **better**: higher in 44 of 44 (needs 28), +0.040 (+0.035 to +0.045) |
| text_long_ridge+gru+ridge_all+gru_all | +0.272 | +0.257 to +0.287 | 0.80 | 44 of 44 | **better**: higher in 43 of 44 (needs 28), +0.047 (+0.040 to +0.054) |
