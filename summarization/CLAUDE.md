# Movie summarisation pipeline (pilot)

## Objective

Take a feature film, break it into scenes, understand each scene and the
whole story, and then rebuild the film from those scenes in three forms:

- **Summary cut (extractive)**: a shorter video made by cutting a selected
  subset of scenes from the original and joining them in story order, with
  a matching short text synopsis. This is the baseline.
- **Hybrid reconstruction**: a scene or the whole film rebuilt from sparse
  real frames: inside every shot one real frame is kept every 2 s, a video
  generation model produces the frames between, and the original audio is
  laid over the result. It has a ground truth (the original), so it
  measures how faithful the generator is.
- **Hybrid summary cut**: a summary that combines real footage with
  generated footage. What is generated in it is not decided yet (see open
  questions).

A full extractive reconstruction (every scene cut and rejoined) is NOT an
output: it would be the original film. Only a short check that the cutting
code is frame-accurate is needed.

Scene selection for the summary cut will eventually be driven by
predicted viewer emotion and narrative turning points. In the pilot,
the scene list for the summary cut is supplied by hand.

## Pilot scope

Build the pipeline end to end on 3-5 films: per-scene description and
embedding, movie synopsis, an extractive summary cut from a hand-written
scene list, and the hybrid outputs. The pilot does not produce model
accuracy results. Do not add emotion models, turning-point models, scene
weighting or automatic scene selection unless asked.

## Pilot films

Work on ONE film end to end before starting the next. Order:

1. Valkaama (2010) - CC BY-SA 3.0, has a screenplay PDF; use script alignment.
   Audio track 0 ("music by Michael Georgi") is the one used throughout.
2. Charade (1963) - public domain, no script; use shot/scene detection
3. Night of the Living Dead (1968) - public domain
4. His Girl Friday (1940) - public domain, dialogue-heavy
5. Honey - Creative Commons, from the HLVU dataset

I supply the video, subtitle and script files myself. Never download
films, subtitles or scripts from the internet on your own; if a file is
missing, stop and tell me which one.

## Hardware

- Jetson AGX Thor (128 GB unified memory, CUDA 13.2, ARM, Jetson Linux):
  the whole pilot runs here. Plain pip torch wheels from the cu132 index
  work (`torch==2.15.0+cu132`). There is no docker access and no sudo.
- MacBook (M4 Pro, 48 GB): optional. The code must stay machine-agnostic:
  the model steps take `--device auto|cuda|mps|cpu`, and the data root comes
  from `config.yaml` or the `MOVIESUM_DATA` environment variable.

Write scripts so each model step reads clips and writes outputs from a
shared folder, with no dependence on the other steps' environment.
If you are unsure which machine you are on, check before installing
anything.

The Thor's system ffmpeg is NVIDIA's cut-down build: no software H.264 or
AAC decoder, no `scale` filter, no libx264 or AAC encoder. `ffprobe` works.
Frame reading goes through OpenCV. Clip cutting and rendering use the full
static ffmpeg build that the pip package `imageio-ffmpeg` ships
(`ffmpeg.binary` in `config.yaml`).

## Directory layout

```
data/
  raw/<film>/            video, subtitles (.srt), script, plot summary. READ-ONLY.
  scenes/<film>/         scenes.json (boundaries and metadata)
  clips/<film>/          one clip per scene or window
  outputs/<film>/        descriptions.jsonl, embeddings/, synopsis.md
  renders/<film>/        summary_cut.mp4, summary_synopsis.md, hybrid/ (hybrid
                         reconstructions), regen/ and bridges/ (generation tests)
  annotations/<film>/    turning_points.csv (written by me, by hand)
src/                     pipeline code, one module per step
scripts/                 thin CLI entry points, one per step
tests/
notes/                   DATA_NOTES.md, per-film QA notes
```

`<film>` is a lowercase hyphenated slug, e.g. `charade-1963`.

## Pipeline steps

Each step is a separate script that takes a film slug, reads the
previous step's files, and writes its own. Every step must be
resumable: skip work whose output already exists unless `--force`.

1. **inspect** - report runtime, resolution, fps, audio tracks,
   subtitle count and coverage. Write `notes/<film>_inspect.md`.
2. **segment** - produce scene boundaries.
   - No script: shot detection (PySceneDetect), then group shots into
     scenes.
   - With script: split at INT./EXT. headings, fuzzy-match each scene's
     dialogue to subtitle lines in order, take first/last matched
     subtitle times as start/end, interpolate scenes with no dialogue,
     snap boundaries to the nearest shot change. Flag unmatched scenes
     as probably cut from the film.
3. **normalise lengths** - merge scenes under 10 s into a neighbour.
   Split scenes over 75 s into windows of at most 60 s with 5 s overlap,
   cutting at shot changes where possible. Save a length histogram.
4. **cut clips** - ffmpeg, 1 fps video, short side 448 px, audio kept
   at 16 kHz mono. Record each clip's start/end time in the film.
5. **describe** (Thor) - run the describe model on each clip with that
   clip's subtitle text in the prompt. The model is WeMM-Video-9B for now
   (`describe.default_variant` in `config.yaml`; provisional, see
   `notes/valkaama-2010_model_eval.md`). Qwen2.5-Omni-7B (`--variant base`),
   WeMM-Video-35B-A3B and Qwen3-Omni-30B-Thinking stay available as
   `--variant` alternatives. Save the structured description
   and a pooled embedding. Log input token count per clip.
6. **merge windows** - combine window descriptions into one per scene
   with a text model; average window embeddings per scene, keeping the
   per-window ones.
7. **synopsis** - give all scene descriptions in order to a text model.
   Every synopsis sentence must cite the scene ids it draws on.
8. **render** - given a film slug and an ordered list of scene ids,
   cut those scenes from the ORIGINAL video in `data/raw/` at full
   quality and join them into one file under `data/renders/<film>/`.
   - `--scenes summary.txt` renders the extractive summary cut from a
     hand-written list. Also write `summary_synopsis.md`: a short synopsis
     built only from the selected scenes' descriptions.
   - `--all` exists only as a check of the cutting code, not as an output:
     run it on a few consecutive scenes, verify the duration matches the
     same stretch of the source to within 1 s, and report any gap or
     overlap between consecutive scenes.
   Never render from the low-resolution analysis clips, and never use
   the overlapping windows; use scene boundaries only.
9. **hybrid reconstruction** (Thor, `scripts/hybrid.py`) - for a scene or
   a time range: lay the stretch on the generator's frame grid, keep one
   real frame every 2 s inside every shot, generate the frames between
   each pair of kept frames with a first/last-frame video model, and lay
   the original audio over the result. Pieces never span a shot change.
   Writes the hybrid video, a side-by-side with the original, and a report
   (share of frames generated, time, SSIM/PSNR against the original).
   Resumable piece by piece. The model is Wan 2.1 FLF2V-14B with the
   lightx2v 4-step LoRA at 832x480 for now (`hybrid.model` in
   `config.yaml`; use a higher resolution only for a final video). See
   `notes/valkaama-2010_regen_eval.md`. Generated video has no sound of
   its own and lips do not follow the speech.
10. **hybrid summary cut** - not designed yet (see open questions).
11. **qa** - write `notes/<film>_qa.md`: scene count, length stats,
   unmatched scenes, clips over the token budget, the cutting check from
   step 8, and a random sample of 10 scenes (times + description) for me
   to check by eye.

The thresholds in steps 3-4 are starting values. Keep them in one
config file, not hard-coded.

## Data formats

`scenes.json` entry:

```json
{
  "scene_id": "charade-1963_s012",
  "start": 754.2,
  "end": 811.9,
  "source": "shot_detection | script_alignment",
  "script_heading": null,
  "match_confidence": null,
  "windows": [{"window_id": "charade-1963_s012_w0", "start": 754.2, "end": 811.9}]
}
```

`descriptions.jsonl` line (one per scene):

```json
{
  "scene_id": "charade-1963_s012",
  "characters": [],
  "location": "",
  "events": "",
  "state_change": "",
  "tone": "",
  "dialogue_summary": ""
}
```

`state_change` is the most important field: what is different at the
end of the scene (goal, relationship, knowledge, stakes). If nothing
changes, say so.

All times are seconds from the start of the video file, as floats.

## Rules

- Never modify anything under `data/raw/`.
- Scenes must tile the film: no gaps and no overlaps, from the first
  frame to the last (credits included, tagged as such). Merging short
  scenes must preserve this. Windows may overlap; scenes may not.
- Rendered videos are derivatives of the source film. Keep them under
  `data/renders/`, do not upload or share them, and record the source
  film's licence in `notes/<film>_inspect.md` (Valkaama is CC BY-SA 3.0,
  so any cut of it carries the same licence and needs attribution).
- All timestamps refer to the specific video file in `data/raw/`. Do not
  assume another copy of the film has the same timing.
- Do not send video, audio or frames to any external API or cloud
  service. Text (scene descriptions, subtitles) may go to a text model.
  This covers video generation too: only locally run models.
- Generated video is also a derivative of the source film: same licence,
  kept under `data/renders/`, never uploaded or shared. Label generated
  footage as generated wherever it is shown next to the original.
- Prefer `.py` scripts over notebooks. One notebook under `notes/` for
  exploring outputs is fine.
- Add tests for segmentation, alignment and length normalisation.
  Model-inference steps need only a smoke test on 2 clips.
- Before a long run, time the step on 20 clips and report the projected
  total. Ask before starting anything that will take over an hour.
- When a step's result looks wrong, stop and report it. Do not tune
  thresholds until the numbers look good without telling me.
- Commit after each working step with a clear message.

## Environment

- Python 3.12 on the Thor (3.11 or later elsewhere). Four virtual
  environments, none of them committed to git:
  - `.venv` - the pipeline steps (`requirements.txt`).
  - `.venv-qwen` - Qwen omni describe models (`requirements-thor.txt`).
  - `.venv-wemm` - WeMM-Video describe models (`requirements-wemm-thor.txt`).
  - `.venv-wan` - video generation (`requirements-wan-thor.txt`).
- Model weights are in the Hugging Face cache under `~/hf`. Run model
  steps with `HF_HUB_OFFLINE=1`.
- ffmpeg must be installed; check with `ffmpeg -version`.
- Expected Mac packages: numpy, pandas, matplotlib, pysrt, rapidfuzz,
  scenedetect, pdfplumber, pytest.

## Later stages (context only, do not build yet)

- Emotion head trained on REELMO viewer-emotion annotations (60 films;
  their video is pending library/copyright approval). Until then,
  REELMO's precomputed per-second features are used in a separate
  project folder.
- Turning-point head (five per film, TRIPOD scheme: opportunity, change
  of plans, point of no return, major setback, climax), trained on my
  manual annotations.
- Scene weights from emotion + turning points + synopsis relevance,
  then automatic scene selection with turning-point coverage, a
  redundancy penalty and a target length. Its output is the scene list
  that the render step already accepts, replacing the hand-written one.

Design choices now should keep scene ids, timestamps and embeddings
stable so these stages can be added without re-running the pilot steps.

## Open questions to raise with me

- Which text model writes the merged descriptions and synopsis
  (`text_models.default` is not set; gpt-oss:120b, qwen3.8:27b and
  gemma4:31b have been run).
- Whether the describe model stays WeMM-Video-9B: to be confirmed on a
  second film.
- Which pooling of the describe model's hidden states is the scene
  embedding. Five are saved per clip; `media_mean` is the working default
  and has not been confirmed.
- How to keep character identity across clips. Each clip is described on
  its own, so the synopsis merges different characters into one person.
- What is generated in the hybrid summary cut: bridges between scenes,
  condensed versions of long scenes, or both.
- How to score a synopsis (a fact checklist from the screenplay has been
  proposed, not built).
- Scene grouping method for films without a script.
- How a scene's or window's 20 emotion ratings become one number: the sum of
  all 20 (used for Valkaama so far), the strongest single emotion, or a mix.
  On Tears of Steel and Sintel the sum favoured lively, positive moments and
  put the sad and frightening ones (the embrace, the kill) below average.
  Applies to Valkaama as well. Until decided, build plans both ways.
