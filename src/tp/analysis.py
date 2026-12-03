"""Break the zero-shot results down: by turning point, by movie, against the
position baselines, and between models.

Run from the repo root:  PYTHONPATH=src python3 -m tp.analysis

Writes:
  results/tables/predictions.csv         one row per (method, movie, turning point)
  results/tables/per_turning_point.csv   TA, PA, D for each turning point
  results/tables/per_movie.csv           TA, PA, D for each movie
  results/tables/paired_differences.csv  model minus baseline, with 95% intervals
  results/tables/agreement.csv           how often two models pick the same scene
  results/tables/analysis.md             the tables above, readable
  results/figures/position_error.png     how far each pick is from the gold scenes
"""

import csv
import itertools
import random
import statistics

from tp import TP_NAMES
from tp.baselines import position_predictions
from tp.data import ROOT, load_gold
from tp.metrics import evaluate, window
from tp.zero_shot import load_result, saved_summaries

RESULTS = ROOT / "results"
METRICS = ("TA", "PA", "D")
BASELINES = ["theory positions", "mean gold position (leave-one-out)"]
BASELINE_LABELS = {
    "theory positions": "Theory position",
    "mean gold position (leave-one-out)": "Mean gold position (leave-one-out)",
}


def load_methods():
    """Return (gold, n_scenes, picks, order).

    picks[method][movie] is the single scene chosen for each turning point; it is
    scored as a three-scene window, like every other method. `order` lists the
    models (best TA first) and then the baselines.
    """
    gold = load_gold()
    movies = sorted(gold)
    picks, n_scenes = {}, {}
    for summary in saved_summaries():
        model = summary["model"]
        if summary["missing"]:
            print(f"skipping {model}: {len(summary['missing'])} movies not scored yet")
            continue
        records = {m: load_result(model, m) for m in movies}
        picks[model] = {m: r["scenes"] for m, r in records.items()}
        n_scenes = {m: r["n_scenes"] for m, r in records.items()}
    if not picks:
        raise SystemExit("no complete zero-shot results to analyse")
    models = list(picks)
    for name, predictions in position_predictions(gold, n_scenes).items():
        # A baseline window is centred on its pick unless it touches the movie's edge.
        picks[name] = {m: [w[len(w) // 2] for w in tps] for m, tps in predictions.items()}
    return gold, n_scenes, picks, models + BASELINES


def windows(picks, n_scenes):
    return {m: [window(s, n_scenes[m]) for s in scenes] for m, scenes in picks.items()}


def signed_gap(scene, gold_scenes):
    """Scenes from the pick to the nearest gold scene; negative means too early."""
    return min((scene - g for g in gold_scenes), key=abs)


def prediction_rows(gold, n_scenes, picks, order):
    rows = []
    for method in order:
        for movie in sorted(gold):
            n = n_scenes[movie]
            for k, name in enumerate(TP_NAMES):
                scene, true = picks[method][movie][k], gold[movie][k]
                gap = signed_gap(scene, true)
                rows.append({
                    "method": method,
                    "movie": movie,
                    "turning_point": name,
                    "n_scenes": n,
                    "predicted_scene": scene,
                    "gold_scenes": " ".join(map(str, true)),
                    "predicted_position": round(scene / (n - 1), 4),
                    "gold_position": round(sum(true) / len(true) / (n - 1), 4),
                    "signed_gap_scenes": gap,
                    "signed_gap_percent": round(100 * gap / n, 2),
                    "hit": int(bool(set(window(scene, n)) & set(true))),
                })
    return rows


def per_turning_point(gold, n_scenes, picks, order):
    rows = []
    for method in order:
        predictions = windows(picks[method], n_scenes)
        for k, name in enumerate(TP_NAMES):
            score = evaluate({m: [p[k]] for m, p in predictions.items()},
                             {m: [gold[m][k]] for m in predictions}, n_scenes)
            gaps = [100 * signed_gap(picks[method][m][k], gold[m][k]) / n_scenes[m]
                    for m in predictions]
            rows.append({"method": method, "turning_point": name,
                         **{x: round(score[x], 2) for x in METRICS},
                         "median_signed_gap_percent": round(statistics.median(gaps), 2)})
    return rows


def per_movie(gold, n_scenes, picks, order):
    rows = []
    for movie in sorted(gold):
        for method in order:
            score = evaluate({movie: windows({movie: picks[method][movie]}, n_scenes)[movie]},
                             {movie: gold[movie]}, n_scenes)
            rows.append({"movie": movie, "n_scenes": n_scenes[movie], "method": method,
                         **{x: round(score[x], 2) for x in METRICS}})
    return rows


def paired_differences(gold, n_scenes, picks, order, runs=2000, seed=0):
    """Model minus reference on the same resampled movies, for every useful pair."""
    models = [m for m in order if m not in BASELINES]
    pairs = [(m, b) for m in models for b in BASELINES]
    pairs += list(itertools.combinations(models, 2))
    preds = {m: windows(picks[m], n_scenes) for m in order}
    movies = sorted(gold)
    per = {m: {movie: evaluate({movie: preds[m][movie]}, {movie: gold[movie]}, n_scenes)
               for movie in movies} for m in order}

    def score(method, sample):
        keys = [f"{m}#{j}" for j, m in enumerate(sample)]
        return evaluate({k: preds[method][m] for k, m in zip(keys, sample)},
                        {k: gold[m] for k, m in zip(keys, sample)},
                        {k: n_scenes[m] for k, m in zip(keys, sample)})

    rng = random.Random(seed)
    samples = [[rng.choice(movies) for _ in movies] for _ in range(runs)]
    resampled = {m: [score(m, s) for s in samples] for m in order}
    full = {m: score(m, movies) for m in order}

    rows = []
    for a, b in pairs:
        for metric in METRICS:
            diffs = sorted(x[metric] - y[metric] for x, y in zip(resampled[a], resampled[b]))
            better = (lambda x, y: x < y) if metric == "D" else (lambda x, y: x > y)
            wins = sum(better(per[a][m][metric], per[b][m][metric]) for m in movies)
            losses = sum(better(per[b][m][metric], per[a][m][metric]) for m in movies)
            rows.append({
                "method": a, "reference": b, "metric": metric,
                "difference": round(full[a][metric] - full[b][metric], 2),
                "low": round(diffs[int(0.025 * runs)], 2),
                "high": round(diffs[int(0.975 * runs) - 1], 2),
                "movies_better": wins, "movies_tied": len(movies) - wins - losses,
                "movies_worse": losses,
            })
    return rows


def agreement(gold, n_scenes, picks, order):
    """For each pair of models: how close their picks are, and whether agreeing
    picks are more often right."""
    models = [m for m in order if m not in BASELINES]
    rows = []
    for a, b in itertools.combinations(models, 2):
        same = near = 0
        gaps, hits = [], {True: [], False: []}
        for movie in gold:
            n = n_scenes[movie]
            for k in range(len(TP_NAMES)):
                x, y = picks[a][movie][k], picks[b][movie][k]
                same += x == y
                near += abs(x - y) <= 1
                gaps.append(100 * abs(x - y) / n)
                hits[abs(x - y) <= 1].append(bool(set(window(x, n)) & set(gold[movie][k])))
        total = len(gaps)
        share = lambda xs: round(100 * sum(xs) / len(xs), 2) if xs else ""
        rows.append({
            "model_a": a, "model_b": b,
            "same_scene_percent": round(100 * same / total, 2),
            "within_one_scene_percent": round(100 * near / total, 2),
            "mean_gap_percent": round(sum(gaps) / total, 2),
            "turning_points_agreeing": len(hits[True]),
            "PA_of_a_when_agreeing": share(hits[True]),
            "PA_of_a_when_disagreeing": share(hits[False]),
        })
    return rows


def write_csv(name, rows):
    path = RESULTS / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def label(method):
    return BASELINE_LABELS.get(method, method)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def write_markdown(order, tp_rows, movie_rows, paired_rows, agreement_rows):
    out = ["# Zero-shot results: breakdowns", "",
           "Built by `python3 -m tp.analysis` from the saved results. All values are "
           "percentages over the 38 test movies.", ""]

    for metric, note in (("PA", "share of movies where the turning point was hit"),
                         ("D", "lower is better")):
        out += [f"## {metric} by turning point", "", f"{metric}: {note}.", ""]
        table = [[label(m)] + [f"{r[metric]:.2f}" for r in tp_rows if r["method"] == m]
                 for m in order]
        out += markdown_table(["Method"] + TP_NAMES, table) + [""]

    out += ["## Median signed gap by turning point", "",
            "Pick minus nearest gold scene, as a share of the movie's scenes. "
            "Negative means the pick is too early.", ""]
    table = [[label(m)] + [f"{r['median_signed_gap_percent']:+.1f}" for r in tp_rows
                           if r["method"] == m] for m in order]
    out += markdown_table(["Method"] + TP_NAMES, table) + [""]

    out += ["## Paired differences", "",
            "Method minus reference, with a 95% bootstrap interval from resampling "
            "movies; both are scored on the same resampled movies. An interval that "
            "excludes zero is a difference these 38 movies support. The last column "
            "counts movies where the method is better / tied / worse.", ""]
    table = [[label(r["method"]), label(r["reference"]), r["metric"],
              f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]",
              f"{r['movies_better']} / {r['movies_tied']} / {r['movies_worse']}"]
             for r in paired_rows]
    out += markdown_table(["Method", "Reference", "Metric", "Difference", "Movies"], table) + [""]

    out += ["## Agreement between models", "",
            "Over 190 turning points. The last two columns give the first model's PA "
            "on the turning points where the two picks are within one scene of each "
            "other, and on the rest.", ""]
    table = [[r["model_a"], r["model_b"], r["same_scene_percent"],
              r["within_one_scene_percent"], r["mean_gap_percent"],
              r["turning_points_agreeing"], r["PA_of_a_when_agreeing"],
              r["PA_of_a_when_disagreeing"]] for r in agreement_rows]
    out += markdown_table(["Model A", "Model B", "Same scene", "Within one scene",
                           "Mean gap", "Agreeing TPs", "PA of A, agreeing",
                           "PA of A, disagreeing"], table) + [""]

    best = order[0]
    scores = sorted((r for r in movie_rows if r["method"] == best),
                    key=lambda r: (r["TA"], -r["D"]))
    out += [f"## Hardest and easiest movies for {best}", ""]
    table = [[r["movie"], r["n_scenes"], f"{r['TA']:.1f}", f"{r['PA']:.0f}", f"{r['D']:.2f}"]
             for r in scores[:8] + scores[-8:]]
    out += markdown_table(["Movie", "Scenes", "TA", "PA", "D"], table) + [""]

    path = RESULTS / "tables" / "analysis.md"
    path.write_text("\n".join(out))
    return path


def plot_position_error(rows, order):
    """One panel per method; one dot per movie at pick minus nearest gold scene."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    methods = [m for m in order if m not in BASELINES]
    methods.append("mean gold position (leave-one-out)")
    gaps = [r["signed_gap_percent"] for r in rows if r["method"] in methods]
    low, high = 10 * (min(gaps) // 10) - 5, 10 * (max(gaps) // 10 + 1) + 5

    fig, axes = plt.subplots(1, len(methods), figsize=(2.5 * len(methods) + 1.2, 3.4),
                             dpi=300, sharey=True)
    for ax, method in zip(axes, methods):
        ax.axvline(0, color=muted, lw=0.8, zorder=1)
        for k, name in enumerate(TP_NAMES):
            y = len(TP_NAMES) - 1 - k
            xs = sorted(r["signed_gap_percent"] for r in rows
                        if r["method"] == method and r["turning_point"] == name)
            # Spread points vertically so every movie stays visible.
            offsets = [((i % 5) - 2) * 0.07 for i in range(len(xs))]
            ax.scatter(xs, [y + o for o in offsets], s=14, color=blue, alpha=0.55,
                       linewidths=0, zorder=3)
            median = statistics.median(xs)
            ax.plot([median, median], [y - 0.32, y + 0.32], color=ink, lw=2, zorder=4)
            ax.text(high, y + 0.36, f"{round(median) or 0:+d}".replace("+0", "0"),
                    va="center", ha="right", fontsize=7, color=muted)
        title = "Mean gold position" if method in BASELINES else method
        ax.set_title(title, fontsize=9, color=ink, pad=6)
        ax.set_xlim(low, high)
        ax.set_ylim(-0.6, len(TP_NAMES) - 0.3)
        ticks = [t for t in range(-90, 91, 30) if low < t < high]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}" if t else "0" for t in ticks], fontsize=8, color=muted)
        ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].set_yticks(range(len(TP_NAMES)))
    axes[0].set_yticklabels(TP_NAMES[::-1], fontsize=9, color=ink)
    fig.supxlabel("Predicted scene minus nearest gold scene (% of the movie's scenes); "
                  "negative is too early", fontsize=9, color=ink, y=0.0)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=blue, alpha=0.55,
                   markersize=4, label="one movie"),
        plt.Line2D([], [], color=ink, lw=2, label="median (value at right)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2,
               frameon=False, fontsize=8, handlelength=1.6)
    fig.subplots_adjust(wspace=0.12)

    path = RESULTS / "figures" / "position_error.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    gold, n_scenes, picks, order = load_methods()
    rows = prediction_rows(gold, n_scenes, picks, order)
    tp_rows = per_turning_point(gold, n_scenes, picks, order)
    movie_rows = per_movie(gold, n_scenes, picks, order)
    paired_rows = paired_differences(gold, n_scenes, picks, order)
    agreement_rows = agreement(gold, n_scenes, picks, order)

    written = [
        write_csv("predictions.csv", rows),
        write_csv("per_turning_point.csv", tp_rows),
        write_csv("per_movie.csv", movie_rows),
        write_csv("paired_differences.csv", paired_rows),
        write_csv("agreement.csv", agreement_rows),
        write_markdown(order, tp_rows, movie_rows, paired_rows, agreement_rows),
        plot_position_error(rows, order),
    ]
    for path in written:
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
