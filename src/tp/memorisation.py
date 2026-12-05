"""Does prior knowledge of the films explain the zero-shot scores?

Two checks, both on the 38 test movies:
  1. Closed book: the score a model gets from the title alone (tp.closed_book),
     against its score when it reads the screenplay (tp.zero_shot).
  2. Popularity: whether better-known films, by Wikipedia page views
     (tp.popularity), get better zero-shot scores.

Run from the repo root:  PYTHONPATH=src python3 -m tp.memorisation
Writes results/memorisation/closed_book_vs_reading.csv, popularity_correlation.csv
and memorisation.md.
"""

import csv
import json
import random

from tp.closed_book import load_result as load_closed
from tp.data import ROOT, load_gold
from tp.metrics import evaluate, window
from tp.zero_shot import load_result as load_open
from tp.zero_shot import saved_summaries

OUT = ROOT / "results" / "memorisation"
METRICS = ("TA", "PA", "D")


def ranks(values):
    """Ranks from 1, with ties given their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def spearman(x, y, runs=10000, seed=0):
    """Rank correlation and a two-sided permutation p-value."""
    rx, ry = ranks(x), ranks(y)
    rho = pearson(rx, ry)
    rng = random.Random(seed)
    shuffled = ry[:]
    extreme = 0
    for _ in range(runs):
        rng.shuffle(shuffled)
        extreme += abs(pearson(rx, shuffled)) >= abs(rho) - 1e-12
    return rho, (extreme + 1) / (runs + 1)


def predictions(records):
    return {m: [window(s, r["n_scenes"]) for s in r["scenes"]] for m, r in records.items()}


def paired_interval(a, b, gold, n_scenes, metric, runs=2000, seed=0):
    """95% bootstrap interval for metric(a) - metric(b) over resampled movies."""
    rng = random.Random(seed)
    movies = sorted(a)
    diffs = []
    for _ in range(runs):
        sample = [rng.choice(movies) for _ in movies]
        keys = [f"{m}#{j}" for j, m in enumerate(sample)]
        g = {k: gold[m] for k, m in zip(keys, sample)}
        n = {k: n_scenes[m] for k, m in zip(keys, sample)}
        score = lambda p: evaluate({k: p[m] for k, m in zip(keys, sample)}, g, n)[metric]
        diffs.append(score(a) - score(b))
    diffs.sort()
    return diffs[int(0.025 * runs)], diffs[int(0.975 * runs) - 1]


def closed_book_rows(models, gold):
    rows = []
    for model in models:
        # Compare on the movies that have a usable answer in both settings.
        movies = [m for m in sorted(gold) if load_closed(model, m) and load_open(model, m)]
        if not movies:
            print(f"skipping {model}: no movies with both results")
            continue
        closed = {m: load_closed(model, m) for m in movies}
        reading = {m: load_open(model, m) for m in movies}
        gold_used = {m: gold[m] for m in movies}
        n_scenes = {m: r["n_scenes"] for m, r in reading.items()}
        pc, pr = predictions(closed), predictions(reading)
        sc, sr = evaluate(pc, gold_used, n_scenes), evaluate(pr, gold_used, n_scenes)
        per = lambda p, metric: [evaluate({m: p[m]}, {m: gold[m]}, n_scenes)[metric]
                                 for m in movies]
        for metric in METRICS:
            low, high = paired_interval(pr, pc, gold, n_scenes, metric)
            rho, p = spearman(per(pc, metric), per(pr, metric))
            rows.append({
                "model": model, "metric": metric, "movies": len(movies),
                "films_reported_known": sum(r["knows_film"] for r in closed.values()),
                "closed_book": round(sc[metric], 2), "reading": round(sr[metric], 2),
                "difference": round(sr[metric] - sc[metric], 2),
                "low": round(low, 2), "high": round(high, 2),
                "per_movie_spearman": round(rho, 3), "p_value": round(p, 4),
            })
    return rows


def popularity_rows(models, gold):
    path = OUT / "pageviews.csv"
    if not path.exists():
        print("no pageviews.csv; run tp.popularity first")
        return []
    with open(path, newline="") as f:
        views = {r["movie"]: int(r["views_2025"]) for r in csv.DictReader(f) if r["views_2025"]}
    rows = []
    for kind, load in (("reading", load_open), ("closed book", load_closed)):
        for model in models:
            movies = [m for m in sorted(gold) if m in views and load(model, m)]
            if not movies:
                continue
            records = {m: load(model, m) for m in movies}
            for metric in METRICS:
                scores = [evaluate({m: predictions({m: records[m]})[m]}, {m: gold[m]},
                                   {m: records[m]["n_scenes"]})[metric] for m in movies]
                rho, p = spearman([views[m] for m in movies], scores)
                rows.append({"setting": kind, "model": model, "metric": metric,
                             "movies": len(movies), "spearman": round(rho, 3),
                             "p_value": round(p, 4)})
    return rows


def write_csv(name, rows):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def write_markdown(closed, popularity):
    out = ["# Memorisation checks", "",
           "Built by `python3 -m tp.memorisation` on the 38 test movies. A model's rows "
           "cover the movies for which it gave a usable answer.", ""]
    if closed:
        out += ["## Closed book against reading the screenplay", "",
                "Closed book: the model gets the title and the scene count only. "
                "Difference is reading minus closed book, with a 95% bootstrap interval "
                "from resampling movies. The last column is the rank correlation, across "
                "movies, between the closed-book score and the reading score.", ""]
        out += table(["Model", "Movies", "Metric", "Closed book", "Reading", "Difference",
                      "Per-movie correlation (p)"],
                     [[r["model"], r["movies"], r["metric"], f"{r['closed_book']:.2f}", f"{r['reading']:.2f}",
                       f"{r['difference']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]",
                       f"{r['per_movie_spearman']:+.2f} ({r['p_value']:.3f})"] for r in closed])
        known = {r["model"]: r["films_reported_known"] for r in closed}
        out += ["", "Films each model said it knew: "
                + ", ".join(f"{m} {k}" for m, k in known.items()) + ".", ""]
    if popularity:
        out += ["## Popularity", "",
                "Rank correlation across movies between English Wikipedia page views in "
                "2025 and the movie's score, with a permutation p-value. For TA and PA a "
                "positive value means better-known films score higher; for D a negative "
                "value does.", ""]
        out += table(["Setting", "Model", "Metric", "Movies", "Spearman", "p"],
                     [[r["setting"], r["model"], r["metric"], r["movies"],
                       f"{r['spearman']:+.2f}", f"{r['p_value']:.3f}"] for r in popularity])
        out += [""]
    path = OUT / "memorisation.md"
    path.write_text("\n".join(out))
    return path


def main():
    gold = load_gold()
    models = [s["model"] for s in saved_summaries() if not s["missing"]]
    closed = closed_book_rows(models, gold)
    popularity = popularity_rows(models, gold)
    written = []
    if closed:
        written.append(write_csv("closed_book_vs_reading.csv", closed))
    if popularity:
        written.append(write_csv("popularity_correlation.csv", popularity))
    written.append(write_markdown(closed, popularity))
    for path in written:
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
