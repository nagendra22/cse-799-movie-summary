# Valkaama: regeneration test (first frame + last frame + text -> video)

Each test takes a 2-second piece of the original film, gives a video model the piece's real
first frame, real last frame and a text description, and compares the generated piece with the
original. Command: `.venv-wan/bin/python scripts/bridge.py valkaama-2010 --regen-at <seconds> --seconds 2 --model <name>`.
Outputs (not in git): `data/renders/valkaama-2010/regen/<start>_2.0s/`.

SSIM and PSNR compare generated and original frames pixel by pixel (SSIM 1.0 = identical). The
"what it shows" column is from still frames only; the videos have not been reviewed in motion.
All runs on the Jetson AGX Thor, one run per cell, seed 0.

## Models on the same piece (2942.76 s: man crouching on a hill, another walks up behind)

| Model | Size | Steps | Time for 2 s | Peak memory | SSIM | PSNR | What it shows |
|---|---|---|---|---|---|---|---|
| wan21-flf2v-14b | 1280x720, 16 fps | 20 | 25 min | 64 GB | 0.80 | 26.8 dB | matches the original |
| wan21-flf2v-14b-4step | 1280x720, 16 fps | 4 | 3 min 51 s | 65 GB | 0.85 | 28.4 dB | matches the original |
| skyreels-v2-df-1.3b | 960x544, 24 fps | 30 | 7 min 19 s | 25 GB | 0.61 | 19.1 dB | does not reach the last frame; the man stands up and bends over, a different person walks away |

Times exclude model load (Wan about 2 min, SkyReels 18 s). At 81 frames (5 s) the full Wan model
took 301 s per step, so 50 steps would be about 4 h 10 min; that run was not made.

Not tested: SkyReels-V2 I2V-1.3B (the diffusers pipeline fails when given a last frame);
LTX-2.5 (gated on Hugging Face, needs a logged-in account that accepted its licence).

## wan21-flf2v-14b-4step on four kinds of piece

| Piece | Start (s) | SSIM | PSNR | What it shows |
|---|---|---|---|---|
| Still shot, small background motion | 2942.76 | 0.85 | 28.4 dB | matches the original |
| Close shot with speech | 2303.00 | 0.94 | 30.7 dB | face, pose and room match; lip movement not checked |
| Action (attack, moving camera) | 5234.00 | 0.66 | 14.0 dB | plausible motion to the right last frame, but not the film's action |
| Crosses a cut between two shots | 2305.28 | 0.85 | 19.3 dB | cross-fades between the shots (double exposure) instead of cutting |

Each of these took 3.5 to 4 minutes for 2 seconds of film.

## Bridge between two different scenes (earlier trial)

Scene 8 last frame to scene 23 first frame, wan21-flf2v-14b, 20 steps, 2 s: starts and ends on the
real frames; in between a fast camera move and an invented person crossing the foreground (the
prompt mentioned a man with a backpack walking up).

## Hybrid reconstruction of a whole scene (scripts/hybrid.py)

Inside every shot one real frame is kept every 2 s; the frames between are generated; the original
audio is laid over the result. Model: wan21-flf2v-14b-4step-480p (832x480, 16 fps, 4 steps).

| Stretch | Film time | Pieces | Frames generated | Generation time | Peak memory | SSIM | PSNR |
|---|---|---|---|---|---|---|---|
| Part of scene 16 | 21.5 s | 13 | 94% | 11.4 min | 53 GB | 0.90 | 27.5 dB |
| Scene 16 (Erik tells Runa that Ari is dead) | 154 s | 83 | 94% | 81.6 min | not recorded | 0.89 | 26.1 dB |

- About 32 s of generation per second of film; the whole film (5586 s) would take about 2 days.
- Lowest-scoring part of scene 16: the wide shot at 42-50 s where one person walks to the table
  and the other sits down (3 of 77 two-second stretches below SSIM 0.8).
- Lips do not follow the speech (the model does not hear the audio).
- Reviewed by the user on 2026-12-04: quality judged good enough at 480p for now; a higher
  resolution is to be used for a final video. This model is the working choice.
