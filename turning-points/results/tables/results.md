| Method | Source | TA | PA | D |
|---|---|---|---|---|
| Random scenes | baseline | 2.08 | 2.96 | 35.39 |
| Theory position | baseline | 6.47 | 8.42 | 9.95 |
| Mean gold position (leave-one-out) | baseline | 10.59 | 16.32 | 7.16 |
| gemma4:31b, zero-shot | zero-shot | 25.29 [18.58, 32.08] | 34.74 [27.37, 42.11] | 9.00 [7.33, 10.87] |
| qwen3.8:27b, zero-shot | zero-shot | 21.47 [16.43, 26.97] | 30.53 [24.74, 35.79] | 8.72 [7.31, 10.21] |
| gpt-oss:120b, zero-shot | zero-shot | 11.18 [7.57, 14.75] | 15.26 [11.05, 19.47] | 22.29 [19.79, 24.89] |
| Theory position (paper) | paper | 4.41 | 6.32 | 11.03 |
| Distribution position (paper) | paper | 5.59 | 7.37 | 10.74 |
| TAM (paper) | paper | 7.94 | 9.47 | 9.42 |
| TAM + audiovisual (paper) | paper | 7.36 | 10.00 | 10.01 |
| GraphTP (paper) | paper | 6.76 | 10.00 | 9.62 |
| GraphTP + audiovisual (paper) | paper | 9.12 | 12.63 | 9.77 |

Brackets are 95% bootstrap intervals over the 38 test movies.
