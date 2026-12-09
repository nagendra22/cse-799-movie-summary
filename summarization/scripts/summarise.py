#!/usr/bin/env python
"""Summary cut: score the scenes, fill the length budget, render the plan from the original film.

  scripts/summarise.py valkaama-2010                 score (if not done) and write the plan
  scripts/summarise.py valkaama-2010 --render        ... and render it with a synopsis
  scripts/summarise.py valkaama-2010 --plan my.txt --name by_hand --render     render a given plan

Scores and plan: data/work/<film>/analysis/.../summary/. Video: data/outputs/<film>/<name>/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import scenes as scenes_io  # noqa: E402
from src import summarise as sm  # noqa: E402
from src.config import film_paths, load_config, resolve_variant  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film")
    ap.add_argument("--share", type=float, help="summary length as a share of the film (default: config)")
    ap.add_argument("--minutes", type=float, help="summary length in minutes, instead of --share")
    ap.add_argument("--plan", help="use this plan file instead of scoring")
    ap.add_argument("--name", help="name of the output folder (default: scorer and share)")
    ap.add_argument("--render", action="store_true", help="render the plan and write its synopsis")
    ap.add_argument("--force", action="store_true", help="score and trim again even if results exist")
    ap.add_argument("--emotion", metavar="METHOD", help="emotion-only plan from a curve of the emotion component "
                    "(e.g. omni_words_trained): no turning points, no text-model scores")
    ap.add_argument("--story-weight", type=float, default=0.0, help="with --emotion: mix the story score (text model) "
                    "into the scene score with this weight (0-1), mix by rank, and keep the turning points first; "
                    "a scene's emotion is then its most emotional minute")
    ap.add_argument("--variant", help="describe model whose descriptions are used (default: config)")
    args = ap.parse_args()

    cfg = load_config()
    sc = cfg["summary"]
    paths = film_paths(cfg, args.film, resolve_variant(cfg, args.variant))
    scenes = scenes_io.read_scenes(paths.scenes_json)
    by_short = {sm.short(s["scene_id"]): s for s in scenes}
    film_s = scenes[-1]["end"]

    if args.plan:
        plan_path, name = Path(args.plan), args.name or Path(args.plan).stem
    else:
        if args.minutes and args.share:
            ap.error("give --minutes or --share, not both")
        share = args.minutes * 60 / film_s if args.minutes else args.share or sc["target_share"]
        name = args.name or f"{sc['scorer']}_{round(share * 100)}pct"
        must, trims, notes = [], {}, {}
        if args.emotion:
            scored = sm.emotion_scores(args.film, paths, cfg, args.emotion, float(sc["max_scene_s"]) if sc.get("max_scene_s") else None)
            scores = {k: v["score"] for k, v in scored["scores"].items()}
            notes = {k: v["reason"] for k, v in scored["scores"].items()}
            trims = scored["trims"]
            for sid, t in trims.items():
                notes[sid] = f"TRIMMED from {t['scene_seconds']:.0f} s to its most emotional stretch | " + notes.get(sid, "")
            name = args.name or f"emotion_{args.emotion}_{round(share * 100)}pct"
            if args.story_weight:
                story = json.loads((sm.summary_dir(paths) / f"scores_{sc['scorer']}.json").read_text(encoding="utf-8"))
                credits = {sm.short(s["scene_id"]) for s in scenes if s.get("tag") == "credits"}
                st = {k: v["score"] for k, v in story["scores"].items() if k not in credits}
                peaks = {k: v["peak"] for k, v in scored["scores"].items() if k not in credits}
                scores = sm.mix_scores(st, peaks, args.story_weight)
                notes = {k: f"mixed {scores[k]:.2f} = story {st[k]} + emotion peak {peaks[k]:+.2f} sd" for k in scores}
                for sid, t in trims.items():
                    notes[sid] = f"TRIMMED from {t['scene_seconds']:.0f} s to its most emotional stretch | " + notes.get(sid, "")
                tp = sm.turning_point_scores(args.film, paths, cfg)
                must = sorted(tp["scores"])
                for k, v in tp["scores"].items():
                    notes[k] = f"TURNING POINT. {v['reason']} | " + notes.get(k, "")
        else:
            scores_file = sm.summary_dir(paths) / f"scores_{sc['scorer']}.json"
            if scores_file.exists() and not args.force:
                scored = json.loads(scores_file.read_text(encoding="utf-8"))
            elif sc["scorer"] == "text_model":
                scored = sm.score_scenes_text_model(args.film, paths, cfg, sc["text_model"])
                print(f"scored {len(scored['scores'])} scenes with {scored['model']} in {scored['seconds']:.0f} s "
                      f"(untrained placeholder); missing: {scored['missing'] or 'none'}")
            else:
                raise SystemExit(f"no scores file {scores_file} for scorer '{sc['scorer']}'")
            scores = {k: v["score"] for k, v in scored["scores"].items()}
            notes = {k: f"score {v['score']}: {v['reason']}" for k, v in scored["scores"].items()}
            must = []
            if sc.get("must_keep") == "turning_points":
                tp = sm.turning_point_scores(args.film, paths, cfg)
                must = sorted(tp["scores"])
                for p in tp["picks"]:
                    print(f"turning point {p['turning_point']:<19} script scene {p['script_scene']:>2} -> {p['scene'] or 'NOT FOUND IN THE FILM'}")
                notes.update({k: f"TURNING POINT. {v['reason']}" for k, v in tp["scores"].items()})
                if not args.name:
                    name = f"tp_{name}"
            elif sc.get("must_keep"):
                raise SystemExit(f"unknown summary.must_keep '{sc['must_keep']}'")
            trims = {}
            if sc.get("max_scene_s"):
                tr = sm.trim_long_scenes(args.film, paths, cfg, sc["text_model"], float(sc["max_scene_s"]), args.force)
                trims = tr["trims"]
                for sid, t in trims.items():
                    notes[sid] = (f"TRIMMED from {t['scene_seconds']:.0f} s to parts {t['kept_parts'][0]}-{t['kept_parts'][1]} "
                                  f"of {t['parts']}: {t['reason']} | " + notes.get(sid, ""))
                if not args.name:
                    name = f"{name}_trim"
        lengths = {sid: t["end"] - t["start"] for sid, t in trims.items()}
        chosen = sm.fill_budget(scenes, scores, share * film_s, must, lengths)
        plan_path = sm.summary_dir(paths) / f"plan_{name}.txt"
        ranges_out = []
        for s in chosen:
            t = trims.get(sm.short(s["scene_id"]))
            ranges_out.append((sm.short(s["scene_id"]), t["start"] if t else s["start"], t["end"] if t else s["end"]))
        sm.write_plan(plan_path, ranges_out, by_short,
                      [f"{args.film}: summary plan, target {share:.0%} of the film",
                       (f"STORY + EMOTION ({args.emotion}): turning points (from the SCREENPLAY) kept first; rest by "
                        f"{args.story_weight:.2f} x story rank (text model, untrained) + {1 - args.story_weight:.2f} x rank of "
                        f"the scene's most emotional minute; long scenes cut to their most emotional {sc.get('max_scene_s')} s"
                        if args.story_weight else
                        f"EMOTION ONLY ({args.emotion}): scenes ranked by mean predicted emotion level; no turning "
                        f"points, no story scores; long scenes cut to their most emotional {sc.get('max_scene_s')} s")] if args.emotion else
                      [f"{args.film}: summary plan, target {share:.0%} of the film",
                       f"kept first: {sc.get('must_keep') or 'nothing'}"
                       + (" (zero-shot, from the SCREENPLAY, by the turning-points component)" if must else ""),
                       f"rest filled by scorer {sc['scorer']} (trained: {scored.get('trained')})",
                       f"scenes over {sc.get('max_scene_s')} s trimmed to their key stretch by a text model (untrained)"
                       if trims else "no trimming"],
                      notes)
        if not args.emotion:
            dist = {}
            for v in scores.values():
                dist[v] = dist.get(v, 0) + 1
            print("score distribution (score: scenes):", dict(sorted(dist.items(), reverse=True)))

    ranges = sm.read_plan(plan_path, by_short)
    total = sum(b - a for _, a, b in ranges)
    print(f"plan {plan_path}: {len(ranges)} ranges from {len({r[0] for r in ranges})} scenes, "
          f"{total / 60:.1f} min ({total / film_s:.0%} of the film)")
    if not args.render:
        return
    out_dir = paths.results_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    report = sm.render_plan(cfg, paths.video, ranges, out_dir / "summary_cut.mp4",
                            cfg["films"][args.film].get("audio_track", 0))
    (out_dir / "plan.txt").write_text(plan_path.read_text(encoding="utf-8"), encoding="utf-8")
    text = sm.summary_synopsis(args.film, paths, cfg, sc["text_model"], [r[0] for r in ranges])
    f = cfg["films"][args.film]
    (out_dir / "summary_synopsis.md").write_text(
        f"# {f['title']}: summary synopsis\n\n{text}\n\n---\n\nWritten by `{sc['text_model']}` from the descriptions of "
        f"the selected scenes only. Source film licence: {f['licence']}; {f['attribution']}.\n", encoding="utf-8")
    (out_dir / "render_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"rendered {report['rendered_seconds'] / 60:.1f} min in {report['render_wall_seconds'] / 60:.1f} min; "
          f"difference from the plan {report['difference_seconds']:+.2f} s")
    print("written:", out_dir / "summary_cut.mp4", "and summary_synopsis.md")


if __name__ == "__main__":
    main()
