# Movie summarisation pipeline (pilot)

## Objective

Take a feature film, break it into scenes, understand each scene and the
whole story, and then rebuild the film from those scenes in two forms:

- **Full reconstruction**: every scene, in order, rendered back into one
  video. This must match the original film and is the correctness check
  for segmentation.
- **Summary cut**: a shorter video made from a selected subset of scenes,
  in story order, with a matching short text synopsis.

Scene selection for the summary cut will eventually be driven by
predicted viewer emotion and narrative turning points. In the pilot,
the scene list for the summary cut is supplied by hand.

## Pilot scope

Build the pipeline end to end on 3-5 films: per-scene description and
embedding, movie synopsis, full reconstruction, and a summary cut from a
hand-written scene list. The pilot does not produce model accuracy
results. Do not add emotion models, turning-point models, scene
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

- Jetson AGX Thor (128 GB, CUDA, ARM, Jetson Linux): the whole pilot runs
  here. Qwen-Omni inference uses NVIDIA's PyTorch container; plain pip
  torch wheels may not work. Some packages may need building from source.
- MacBook (M4 Pro, 48 GB): optional. The code must stay machine-agnostic:
  the Qwen step takes `--device auto|cuda|mps|cpu`, and the data root comes
  from `config.yaml` or the `MOVIESUM_DATA` environment variable.

Write scripts so the Qwen step reads clips and writes outputs from a
shared folder, with no dependence on the other steps' environment.
If you are unsure which machine you are on, check before installing
anything.

The Thor's system ffmpeg is NVIDIA's cut-down build: no software H.264 or
AAC decoder, no `scale` filter, no libx264 or AAC encoder. `ffprobe` works.
Frame reading currently goes through OpenCV. Clip cutting and rendering
need a full ffmpeg build (not chosen yet).

## Directory layout

```
data/
  raw/<film>/            video, subtitles (.srt), script, plot summary. READ-ONLY.
  scenes/<film>/         scenes.json (boundaries and metadata)
  clips/<film>/          one clip per scene or window
  outputs/<film>/        descriptions.jsonl, embeddings/, synopsis.md
  renders/<film>/        full_reconstruction.mp4, summary_cut.mp4, summary_synopsis.md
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
   - `--all` renders every scene in order (full reconstruction).
     Verify its duration matches the source to within 1 s and report
     any gap or overlap between consecutive scenes.
   - `--scenes summary.txt` renders a summary cut from a hand-written
     list. Also write `summary_synopsis.md`: a short synopsis built
     only from the selected scenes' descriptions.
   Never render from the low-resolution analysis clips, and never use
   the overlapping windows; use scene boundaries only.
9. **qa** - write `notes/<film>_qa.md`: scene count, length stats,
   unmatched scenes, clips over the token budget, reconstruction
   duration check, and a random sample of 10 scenes (times +
   description) for me to check by eye.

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

- Python 3.12 on the Thor (3.11 or later elsewhere), virtual environment in `.venv`, dependencies pinned in
  `requirements.txt` (Mac) and `requirements-thor.txt` (Thor).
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

- Which model writes the merged descriptions and synopsis (not decided).
- Whether Qwen embeddings should be mean-pooled last hidden states or
  something else; propose an option and explain it before implementing.
- Scene grouping method for films without a script.

