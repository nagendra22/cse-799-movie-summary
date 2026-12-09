# Summarization: from a film to a hybrid summary

This component takes one film, splits it into scenes, describes each scene, writes the story of
the film, chooses the scenes to keep and rebuilds them as a hybrid summary. The choice of scenes
uses the predictions of the [emotion](../emotion/README.md) and
[turning-points](../turning-points/README.md) components.

## Stages

`../run_film.sh <film> [stage ...]` runs these in order; each stage is one or more scripts here.

| Stage | Scripts | What it does |
|---|---|---|
| prepare | `inspect_film`, `segment`, `normalise`, `cut_clips` | data preparation, see below |
| describe | `describe`, `merge_windows` | a description of every scene |
| synopsis | `synopsis` | the story of the film, every sentence citing its scenes |
| plan | `summarise` | scene scores and the list of ranges to keep |
| preview | `summarise --plan ... --render` | the plan cut from the original film |
| generate | `hybrid --plan ...` | the hybrid summary |

Every script takes the film's name, reads the files of the step before it, and skips work that
is already done unless `--force` is given.

### Data preparation

The scene split is preparation, not part of the method. It follows the usual approach of
aligning a screenplay to subtitles.

1. **Segment.** The screenplay is split at its scene headings. Each scene's dialogue is matched
   to the subtitle lines, which gives it a start and an end time; scenes without dialogue are
   placed between their neighbours; boundaries are moved to the nearest shot change. Scenes of
   the screenplay that are not found are reported as probably cut from the film.
2. **Normalise.** Scenes under 10 s are merged into a neighbour. Scenes over 75 s are split into
   windows of at most 60 s with 5 s overlap, cut at shot changes where possible. Scenes tile the
   film with no gaps and no overlaps; windows are only a way to show a long scene to the
   describe model in pieces.
3. **Cut clips.** One small clip per window (1 frame per second, 448 px, 16 kHz mono) for the
   describe model. The summary is never made from these.

For Valkaama: 57 screenplay scenes, 46 placed in the film, 43 after merging, 116 windows.
Mistakes in this alignment carry through to everything after it, including where the turning
points fall in the film.

### Describe and synopsis

A video-language model watches each clip, with that clip's subtitle text in the prompt, and
fills in a fixed form: characters, location, events, what changed by the end, tone, and a
dialogue summary. A text model merges the windows of a scene into one description and then
writes a synopsis of about 400 words from all scenes in order.

### Plan

Each scene gets a score from up to three sources:

- **story**: a text model rates each scene 0 to 10 for how much it matters to the plot;
- **emotion**: the predicted viewer-emotion curve (`trained_dialogue` or `zero_shot`);
- **turning points**: the five screenplay picks, mapped to scenes, which are always kept.

The default plan keeps the turning-point scenes, then fills the length with the scenes that rank
highest on a mix of story (two thirds) and the scene's most emotional minute (one third). A scene
longer than three minutes is cut to its most emotional three minutes. The plan is a text file,
one kept range per line, which can be edited by hand and rendered as it is.

```bash
.venv/bin/python scripts/summarise.py valkaama-2010 --emotion trained_dialogue --story-weight 0.67 --minutes 16 --name tp_story_emotion_16min
```

Other combinations exist through the same script: story, with or without the turning points
kept first (no `--emotion`; `summary.must_keep` in the config), and emotion only (`--emotion`
without `--story-weight`).

### Preview and generate

The **preview** cuts the plan's ranges from the original film at full quality. It takes minutes
and exists to check a plan before generating.

The **hybrid summary** is the result. Each range is laid on the video model's frame grid; inside
every shot one real frame is kept every 2 seconds, and the model generates the frames between
each pair of kept frames from those two frames and a short text prompt (generative keyframe
interpolation). Pieces never cross a shot change, and the original audio is laid over the
result. The run is resumable piece by piece and writes the video, a side-by-side with the
original, and a report with the share of generated frames and the similarity to the original.

## Models and why

| Step | Model | Reason |
|---|---|---|
| describe | WeMM-Video-9B | Of five models on 38 clips, the four newer ones caught 16 to 17 of 20 plot points, and this one was 1.5 to 5 times faster. [notes/valkaama-2010_model_eval.md](notes/valkaama-2010_model_eval.md) |
| merge, synopsis, story score | gpt-oss:120b | Of three text models it was the fastest, kept closest to the requested length and drew on the most scenes. |
| generate | Wan 2.1 FLF2V-14B with a 4-step LoRA, at 480p | It matched the original footage as well as the full 20-step model and was about six times faster. [notes/valkaama-2010_regen_eval.md](notes/valkaama-2010_regen_eval.md) |

The describe-model scores are one reader's judgement of the descriptions against the screenplay,
on one film. The other models stay available: `describe.py --variant <name>` and
`regen_test.py --model <name>`, with their settings in `config.yaml`.

## Data layout

All paths are under the repository's `data/` folder (`data_root` in `config.yaml`).

```
data/inputs/<film>/                the film, its subtitles (.srt) and its screenplay (.pdf)
data/work/<film>/scenes/           scene boundaries and shot changes
data/work/<film>/clips/            analysis clips, one per window
data/work/<film>/analysis/         descriptions, synopsis, scene scores and plans
                                   (variants/<model>/ for each describe model)
data/work/<film>/emotion/          emotion curves, written by the emotion component
data/work/<film>/turning_points/   turning points, written by the turning-points component
data/work/<film>/hybrid/           hybrid reconstructions of single scenes
data/work/<film>/regen_test/       regeneration tests
data/outputs/<film>/<name>/        the preview cut; <name>_hybrid/ holds the hybrid summary
```

Scene ids look like `valkaama-2010_s012`, windows like `valkaama-2010_s012_w0`. All times are
seconds from the start of the video file in `data/inputs/`, and refer to that file only.

## Setup

Each group of steps has its own environment, because the models need different library versions.

| Environment | Requirements file | Used by |
|---|---|---|
| `.venv` | `requirements.txt` | prepare, merge, synopsis, plan, preview |
| `.venv-wemm` | `requirements-wemm-thor.txt` | describe (WeMM-Video models) |
| `.venv-wan` | `requirements-wan-thor.txt` | generate, regeneration test |
| `.venv-qwen` | `requirements-thor.txt` | describe with the Qwen omni models (comparison only) |

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

The text steps use a local [Ollama](https://ollama.com) server. Cutting and rendering use the
ffmpeg build that the `imageio-ffmpeg` package ships, because the Jetson's system ffmpeg cannot
encode. All tunable values are in `config.yaml`; nothing is hard-coded in `src/`. A film needs an
entry under `films:` there (title, licence, attribution, audio track).

## Limitations

- **Characters are not tracked across clips.** Each clip is described on its own, so a character
  may be named in one clip and described by appearance in the next, and the synopsis sometimes
  merges two people or swaps them. In Valkaama's synopsis the scene in which Ari gives Magnus his
  keys is told as Lasse giving them. Carrying notes from clip to clip was tried and abandoned:
  the notes leaked into the descriptions.
- **The story score is not trained.** It is a text model's rating of each description.
- **No score for a summary.** Nothing measures how much of the story a summary keeps.
- **The emotion level is the sum of all 20 emotions**, which favours lively moments over sad or
  frightening ones.
- **Generation invents motion.** Fast action is replaced by plausible but different movement,
  lips do not follow the speech, and the result is 480p at 16 frames per second.
- **A screenplay is required** for the scene split.

## Rules for the film material

- Nothing under `data/inputs/` is modified.
- No video, audio or frame is sent to an outside service; only locally run models are used.
- A cut or generated version of a film is a derivative of it and carries its licence and
  attribution. Generated footage is labelled as generated wherever it is shown next to the
  original.
