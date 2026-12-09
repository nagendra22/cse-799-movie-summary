# REELMO emotion + turning-point project

Goal: predict viewer emotion over time (20 labels) from REELMO's
precomputed per-second features, then use emotion curves to help
locate five narrative turning points per movie.

Data: data/raw/ holds REELMO .tar files (one per movie) from Figshare.
No video files. Read the dataset READMEs before assuming any format.

Rules:
- Never modify data/raw/. Write derived data to data/processed/.
- Split train/val/test by MOVIE, never by time window.
- Every model must be compared to a baseline (predict-the-mean for
  emotion, position-only for turning points).
- Report results with cross-validation across movies.
- Keep it runnable on a laptop CPU for now.

On the Jetson Thor, read docs/thor.md first.
