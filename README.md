# A Hybrid Extractive-Generative Framework for Affective Movie Summarization

CSE 799 project, University at Buffalo. This repository is a checkpoint of work in progress.

The goal is a short version of a feature film that keeps its story, its turning points and its
emotional moments, with most of the footage generated instead of copied. The pipeline:

1. predicts what viewers feel over the course of the film (20 emotions per 30 seconds),
2. finds the film's five narrative turning points,
3. describes every scene and writes the story of the film,
4. chooses the scenes to keep, and
5. rebuilds those scenes as a **hybrid summary**: one real frame is kept every 2 seconds inside
   each shot, a video model generates the frames between, and the original sound is laid over it.

```mermaid
flowchart LR
    IN["film, subtitles,<br>screenplay"] --> EMO["emotion<br>(emotion/)"]
    IN --> TP["turning points<br>(turning-points/)"]
    IN --> PREP["prepare<br>scenes and clips"]
    PREP --> DESC["describe<br>every scene"] --> SYN["synopsis"]
    EMO --> PLAN["plan<br>scenes to keep"]
    TP --> PLAN
    SYN --> PLAN
    PLAN --> PREV["preview<br>plain cut"] --> GEN["generate<br>hybrid summary"]
```

Everything was developed and run on one film, *Valkaama* (2010, 93 minutes, CC BY-SA 3.0).

## Results

**Videos and files.** The film's inputs, the trained emotion model and the result videos are
shared as one folder. The link to it is given in the project report.

| File under `outputs/` | What it is |
|---|---|
| `valkaama-2010/tp_story_emotion_16min_hybrid/hybrid_summary.mp4` | the 16-minute hybrid summary: 95% of its frames are generated |
| `valkaama-2010/tp_story_emotion_16min_hybrid/hybrid_summary_vs_original.mp4` | the same, next to the original footage |
| `valkaama-2010/tp_story_emotion_16min/summary_cut.mp4` | the preview: the same scenes cut from the original film |
| `sintel-2010/demo/`, `tears-of-steel-2012/demo/` | two short films with the predicted emotions and turning points drawn on them, in full and as a hybrid summary. These are demonstrations made with an earlier variant of the pipeline. |

**Viewer emotion** ([emotion/](emotion/README.md)). Models are trained on the REELMO viewer
ratings and scored by correlation with the viewers on movies they were not trained on.

| Model, tested on 15 movies set aside before tuning | Mean correlation |
|---|---|
| Asking an omni model directly, dialogue only, nothing trained | +0.082 |
| Trained on REELMO's own picture, sound and word features (ridge + GRU) | +0.267 |
| **Trained on an omni model's reading of the dialogue (ridge + GRU), used in the pipeline** | **+0.262** |
| The two trained models averaged | +0.309 |

For scale, two halves of the viewers of a movie agree with each other at +0.37.

**Turning points** ([turning-points/](turning-points/README.md)). A local language model reads
the whole screenplay and picks one scene per turning point, with no training. Scored on the 38
test movies of TRIPOD (TA = share of gold scenes found, higher is better).

| Method | TA |
|---|---|
| Position guessing (mean gold position) | 10.59 |
| GraphTP + audiovisual (numbers from the paper) | 9.12 |
| gemma4:31b, zero-shot | 25.29 |
| qwen3.8:27b, zero-shot | 21.47 |
| gpt-oss:120b, zero-shot | 11.18 |

From the title alone, no model reaches the position baseline, so the scores come from reading
the screenplay and not from remembering the film.

**Summarization** ([summarization/](summarization/README.md)), on Valkaama: 43 scenes described
in 116 clips, a synopsis, a 16-minute plan (turning points first, then story and emotion), a
preview cut and the hybrid summary. The hybrid summary's frames match the original at a mean
SSIM of 0.86. There is no measure yet of how good a summary is.

## Repository layout

```
run_film.sh          run a film through the pipeline, or single stages
scripts/check_data.py  verify the downloaded files
emotion/             viewer-emotion prediction: analyses on REELMO, prediction for a new film
turning-points/      turning-point prediction: analyses on TRIPOD, prediction for a new film
summarization/       scenes, descriptions, synopsis, plan, preview cut, hybrid summary
data/                inputs, model, working files and results (mostly not in git; see below)
```

## Setup

The project was built on an NVIDIA Jetson AGX Thor (128 GB shared memory, CUDA 13.2, Python
3.12). The requirements files pin the versions used there.

**1. Data.** Download the shared folder (link in the project report) and unzip it into `data/`, so that
`data/inputs/`, `data/models/` and `data/outputs/` exist. Then check it:

```bash
python3 scripts/check_data.py            # inputs and the model
python3 scripts/check_data.py --outputs  # also the reference videos
```

| Folder | Contents |
|---|---|
| `data/inputs/valkaama-2010/` | the film (7.1 GB), English subtitles, English screenplay |
| `data/models/trained_dialogue/model.npz` | the trained emotion model (1 MB) |
| `data/outputs/` | the reference results listed above |
| `data/work/valkaama-2010/` | in git: Valkaama's scene list, descriptions, synopses, scene scores, plan, emotion curves and turning points, so the plan can be rebuilt without a GPU |

All scene times refer to this exact video file; another copy of the film may not line up.

**2. Python environments**, one per group of steps:

```bash
(cd turning-points && python3 -m venv .venv && .venv/bin/python -m pip install -e .)
(cd emotion        && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements-thor.txt)
(cd summarization  && python3 -m venv .venv      && .venv/bin/python -m pip install -r requirements.txt)
(cd summarization  && python3 -m venv .venv-wemm && .venv-wemm/bin/python -m pip install -r requirements-wemm-thor.txt)
(cd summarization  && python3 -m venv .venv-wan  && .venv-wan/bin/python  -m pip install -r requirements-wan-thor.txt)
```

**3. Models and tools.**

| Needed for | What |
|---|---|
| emotion | `Qwen/Qwen2.5-Omni-7B` in the local Hugging Face cache, at the revision named in the model file |
| describe | `tencent/WeMM-Video-9B` in the Hugging Face cache |
| generate | `Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers` and the `lightx2v/Wan2.1-Distill-Loras` 4-step LoRA |
| turning points, synopsis, plan | [Ollama](https://ollama.com) serving `gemma4:31b` (turning points; context window of at least 131072 tokens) and `gpt-oss:120b` (text steps) |
| other | `ffprobe`, and `pdftotext` (poppler-utils) for the screenplay |

Model revisions are pinned in `summarization/config.yaml`. Model steps run with
`HF_HUB_OFFLINE=1`; nothing is downloaded during a run, and no video, audio or frame is sent to
an outside service.

## Running a film

```bash
./run_film.sh valkaama-2010                 # every stage up to the preview cut
./run_film.sh valkaama-2010 --generate      # ... and the hybrid summary
./run_film.sh valkaama-2010 plan preview    # only the stages named
./run_film.sh valkaama-2010 --minutes 16    # summary length (default: 0.33 of the film)
```

| Stage | What it does | Time on Valkaama |
|---|---|---|
| `check` | the downloaded files match their checksums | under a minute |
| `emotion` | emotion curves from the subtitles | 30 s |
| `turning-points` | five turning points from the screenplay | 3 min |
| `prepare` | scenes from the screenplay and subtitles, windows of at most 60 s, analysis clips | minutes |
| `describe` | a description of every scene | 47 min, plus 13 min to merge the windows |
| `synopsis` | the story of the film, each sentence citing its scenes | 2 min |
| `plan` | the scenes to keep: turning points first, then a mix of story and emotion | seconds |
| `preview` | the plan cut from the original film, for checking it | 7 min |
| `generate` | the hybrid summary | 8.5 h for 16 minutes |

Times are from the runs that produced the reference results. Every stage skips work that is
already done, so a stopped run can be restarted; `--force` redoes it. The published summary is
16 minutes long because generation is slow; the default length is a third of the film.

A new film needs its video, `.srt` subtitles and screenplay PDF in `data/inputs/<film>/` and an
entry under `films:` in `summarization/config.yaml`.

## Reproducing the analyses

- **Emotion:** cross-validation on 59 REELMO movies, the comparison of inputs, and the final
  test on 15 movies. See [emotion/README.md](emotion/README.md). Needs the REELMO dataset.
- **Turning points:** `bash turning-points/scripts/rebuild_tables.sh` rebuilds every table and
  figure from the saved model answers without running a model. See
  [turning-points/README.md](turning-points/README.md). Needs the TRIPOD and GraphTP data.
- **Summarization:** the comparisons of describe models, text models and video models on
  Valkaama are in [summarization/notes/](summarization/notes/).

## Limitations

- **One film.** The full pipeline has been run on Valkaama only.
- **No measure of summary quality.** Nothing yet scores whether a summary keeps the story.
- **Characters are not tracked across clips.** Each clip is described on its own, so the synopsis
  sometimes merges two characters into one or swaps them.
- **Emotion is predicted from dialogue only.** The trained model reads the subtitles; picture
  and sound are not used for a new film.
- **Turning points need a screenplay**, and so does the scene split.
- **Generated footage is plausible, not faithful.** Fast action is replaced by different motion,
  and lips do not follow the speech.

## Next steps

One omni model for both emotion and turning points (a shared backbone with two heads, trained
jointly), which needs more emotion data and lawful access to the films themselves; an evaluation
on many films, by viewers and by automatic scores; independent controls for story, emotion and
turning points with an ablation over them; and full-film reconstruction as a baseline and as a
form of generative video compression. The report describes these.

## Credits and licences

- *Valkaama* (2010): Valkaama Open Source Movie Project (www.valkaama.com), directed by Tim
  Baumann. CC BY-SA 3.0. Every cut and generated version of it here carries the same licence.
- *Sintel* (2010) and *Tears of Steel* (2012): (CC) Blender Foundation, durian.blender.org and
  mango.blender.org. CC BY 3.0.
- REELMO (viewer-emotion ratings), TRIPOD and GraphTP (turning-point annotations): see the
  component READMEs.
- Generated footage is labelled as generated wherever it is shown next to the original.
