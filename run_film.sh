#!/bin/bash
# Run the pipeline on one film, or one or more of its stages.
#
#   ./run_film.sh valkaama-2010                 every stage up to the preview cut
#   ./run_film.sh valkaama-2010 --generate      ... and the hybrid summary (hours of GPU time)
#   ./run_film.sh valkaama-2010 plan preview    only the stages named
#
# Stages, in order:
#   check           the film's downloaded files match data/SHA256SUMS.txt
#   emotion         viewer-emotion curves from the subtitles (trained_dialogue)
#   turning-points  five turning points from the screenplay (zero-shot, local model via Ollama)
#   prepare         scenes, windows and analysis clips
#   describe        a description of every scene (video-language model, GPU)
#   synopsis        the story of the whole film
#   plan            which scenes to keep: turning points first, then story and emotion
#   preview         the plan cut from the original film (minutes; for checking the plan)
#   generate        the hybrid summary: sparse real frames, the rest generated (GPU, hours)
#
# Options:
#   --minutes N | --share X   length of the summary (default: summary.target_share in
#                             summarization/config.yaml, 0.33 of the film)
#   --zero-shot               in the emotion stage, also ask the omni model directly (GPU)
#   --force                   redo work that is already done
#
# Every stage skips work whose result exists, so a stopped run can be started again.
# The film needs an entry under `films:` in summarization/config.yaml and its video, subtitles and
# screenplay in data/inputs/<film>/. Model weights are read from the local Hugging Face cache.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
STAGES_ALL=(check emotion turning-points prepare describe synopsis plan preview generate)
STORY_WEIGHT=0.67          # share of the story rank in the story + emotion mix
EMOTION_METHOD=trained_dialogue

usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

[ $# -ge 1 ] || usage 1
case "$1" in -h|--help) usage ;; esac
FILM="$1"; shift
STAGES=(); GENERATE=0; ZERO_SHOT=0; FORCE=(); LENGTH=(); LABEL=""
while [ $# -gt 0 ]; do
    case "$1" in
        --generate)  GENERATE=1 ;;
        --zero-shot) ZERO_SHOT=1 ;;
        --force)     FORCE=(--force) ;;
        --minutes)   LENGTH=(--minutes "$2"); LABEL="${2}min"; shift ;;
        --share)     LENGTH=(--share "$2"); LABEL="$(awk -v s="$2" 'BEGIN { printf "%.0fpct", s * 100 }')"; shift ;;
        -h|--help)   usage ;;
        -*)          echo "unknown option $1" >&2; usage 1 ;;
        *)           [[ " ${STAGES_ALL[*]} " == *" $1 "* ]] || { echo "unknown stage '$1'" >&2; usage 1; }
                     STAGES+=("$1") ;;
    esac
    shift
done
if [ ${#STAGES[@]} -eq 0 ]; then
    STAGES=(check emotion turning-points prepare describe synopsis plan preview)
    [ "$GENERATE" -eq 1 ] && STAGES+=(generate)
fi

need() {  # need <python> <how to create it>
    [ -x "$1" ] || { echo "Missing Python environment: $1" >&2; echo "Create it with: $2" >&2; exit 1; }
}
SUM="$ROOT/summarization"; EMO="$ROOT/emotion"; TP="$ROOT/turning-points"
PY_SUM="$SUM/.venv/bin/python"; PY_EMO="$EMO/.venv/bin/python"; PY_TP="$TP/.venv/bin/python"
need "$PY_SUM" "cd summarization && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"

# Paths and settings of the film (FILM_VIDEO, FILM_SUBTITLES, FILM_SCRIPT, FILM_SECONDS, EMOTION_DIR,
# PLAN_DIR, TP_MODEL, TP_FILE, DESCRIBE_ENV, ...).
eval "$(cd "$SUM" && "$PY_SUM" scripts/film_info.py "$FILM")"
if [ -z "$LABEL" ]; then
    SHARE="$(cd "$SUM" && "$PY_SUM" -c 'import yaml; print(yaml.safe_load(open("config.yaml"))["summary"]["target_share"])')"
    LABEL="$(awk -v s="$SHARE" 'BEGIN { printf "%.0fpct", s * 100 }')"
fi
NAME="tp_story_emotion_${LABEL}"
PLAN="$PLAN_DIR/plan_${NAME}.txt"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

stage() { echo; echo "=== $FILM: $1 ==="; }

for STAGE in "${STAGES[@]}"; do
    case "$STAGE" in
    check)
        stage "check the downloaded files"
        python3 "$ROOT/scripts/check_data.py" "$FILM"
        ;;
    emotion)
        stage "emotion curves ($EMOTION_METHOD)"
        need "$PY_EMO" "cd emotion && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements-thor.txt"
        if [ -f "$EMOTION_DIR/$EMOTION_METHOD.json" ] && [ ${#FORCE[@]} -eq 0 ]; then
            echo "$EMOTION_DIR/$EMOTION_METHOD.json exists; use --force to redo."
        else
            (cd "$EMO" && "$PY_EMO" -I scripts/predict_saved_model.py \
                --saved "$DATA_ROOT/models/trained_dialogue/model.npz" --name "$FILM" \
                --srt "$FILM_SUBTITLES" --duration "$FILM_SECONDS" --out-dir "$EMOTION_DIR")
        fi
        EXPORT=(--trained-dialogue "$EMOTION_DIR/predictions.npz")
        if [ "$ZERO_SHOT" -eq 1 ]; then
            if [ ! -f "$EMOTION_DIR/asked_ratings.npz" ] || [ ${#FORCE[@]} -gt 0 ]; then
                MODEL="$(cd "$EMO" && "$PY_EMO" -I -c 'import sys, numpy; print(str(numpy.load(sys.argv[1])["language_model"]))' "$EMOTION_DIR/predictions.npz")"
                (cd "$EMO" && "$PY_EMO" -I scripts/ask_ratings_new_movie.py --name "$FILM" --film "$FILM_VIDEO" \
                    --srt "$FILM_SUBTITLES" --trained "$EMOTION_DIR/predictions.npz" --model "$MODEL" \
                    --out-dir "$EMOTION_DIR/zero_shot_report" --processed-dir "$EMOTION_DIR")
            fi
            EXPORT+=(--zero-shot "$EMOTION_DIR/asked_ratings.npz")
        fi
        if [ -f "$EMOTION_DIR/predictions.npz" ]; then
            (cd "$EMO" && "$PY_EMO" -I scripts/export_emotion_curves.py --name "$FILM" --duration "$FILM_SECONDS" \
                "${EXPORT[@]}" --out-dir "$EMOTION_DIR")
        fi
        ;;
    turning-points)
        stage "turning points ($TP_MODEL)"
        if [ -f "$TP_FILE" ] && [ ${#FORCE[@]} -eq 0 ]; then
            echo "$TP_FILE exists; use --force to redo."
        else
            need "$PY_TP" "cd turning-points && python3 -m venv .venv && .venv/bin/python -m pip install -e ."
            (cd "$TP" && PYTHONPATH=src "$PY_TP" -m tp.predict "$FILM_SCRIPT" --name "$FILM" --model "$TP_MODEL" --out "$TP_FILE")
        fi
        ;;
    prepare)
        stage "prepare: scenes, windows and clips"
        (cd "$SUM" && "$PY_SUM" scripts/inspect_film.py "$FILM" "${FORCE[@]}" \
                   && "$PY_SUM" scripts/segment.py "$FILM" "${FORCE[@]}" \
                   && "$PY_SUM" scripts/normalise.py "$FILM" "${FORCE[@]}" \
                   && "$PY_SUM" scripts/cut_clips.py "$FILM" "${FORCE[@]}")
        ;;
    describe)
        stage "describe every scene"
        PY_DESC="$SUM/$DESCRIBE_ENV/bin/python"
        need "$PY_DESC" "see the requirements file for $DESCRIBE_ENV in summarization/"
        (cd "$SUM" && "$PY_DESC" scripts/describe.py "$FILM" "${FORCE[@]}" \
                   && "$PY_SUM" scripts/merge_windows.py "$FILM" "${FORCE[@]}")
        ;;
    synopsis)
        stage "synopsis of the film"
        (cd "$SUM" && "$PY_SUM" scripts/synopsis.py "$FILM" "${FORCE[@]}")
        ;;
    plan)
        stage "plan: $NAME"
        (cd "$SUM" && "$PY_SUM" scripts/summarise.py "$FILM" --emotion "$EMOTION_METHOD" \
            --story-weight "$STORY_WEIGHT" "${LENGTH[@]}" --name "$NAME")
        ;;
    preview)
        stage "preview cut: $NAME"
        [ -f "$PLAN" ] || { echo "No plan $PLAN: run the plan stage first." >&2; exit 1; }
        if [ -f "$FILM_RESULTS/$NAME/summary_cut.mp4" ] && [ ${#FORCE[@]} -eq 0 ]; then
            echo "$FILM_RESULTS/$NAME/summary_cut.mp4 exists; use --force to redo."
        else
            (cd "$SUM" && "$PY_SUM" scripts/summarise.py "$FILM" --plan "$PLAN" --name "$NAME" --render)
        fi
        ;;
    generate)
        stage "hybrid summary: ${NAME}_hybrid"
        [ -f "$PLAN" ] || { echo "No plan $PLAN: run the plan stage first." >&2; exit 1; }
        need "$SUM/.venv-wan/bin/python" "cd summarization && python3 -m venv .venv-wan && .venv-wan/bin/python -m pip install -r requirements-wan-thor.txt"
        (cd "$SUM" && .venv-wan/bin/python scripts/hybrid.py "$FILM" --plan "$PLAN" --name "$NAME")
        ;;
    esac
done
echo
echo "Done: ${STAGES[*]}. Results are under data/outputs/$FILM/."
