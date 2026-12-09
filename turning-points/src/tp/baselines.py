"""Position-only baselines: predict each turning point from where it usually falls.

Run from the repo root:  PYTHONPATH=src python3 -m tp.baselines
"""

import json
import random

from tp import TP_NAMES
from tp.data import ROOT, load_gold, load_movie
from tp.metrics import evaluate, window

# Expected positions from screenwriting theory, as a fraction of the screenplay.
THEORY_POSITIONS = [0.10, 0.25, 0.50, 0.75, 0.945]


def scene_at(fraction, n_scenes):
    return min(n_scenes - 1, max(0, round(fraction * (n_scenes - 1))))


def predict_from_positions(positions, n_scenes):
    return [window(scene_at(p, n_scenes), n_scenes) for p in positions]


def mean_gold_positions(gold, n_scenes, exclude=None):
    """Average relative position of each turning point's gold scenes."""
    positions = []
    for k in range(len(TP_NAMES)):
        values = [
            sum(tps[k]) / len(tps[k]) / (n_scenes[movie] - 1)
            for movie, tps in gold.items()
            if movie != exclude
        ]
        positions.append(sum(values) / len(values))
    return positions


def position_predictions(gold, n_scenes):
    """Predictions of the two fixed-position baselines, keyed by baseline name."""
    return {
        "theory positions": {
            m: predict_from_positions(THEORY_POSITIONS, n_scenes[m]) for m in gold
        },
        # Leave-one-out: each movie is predicted from the other movies' gold positions.
        "mean gold position (leave-one-out)": {
            m: predict_from_positions(mean_gold_positions(gold, n_scenes, exclude=m), n_scenes[m])
            for m in gold
        },
    }


def main():
    gold = load_gold()
    n_scenes = {movie: len(load_movie(movie)["scenes"]) for movie in gold}
    fixed = position_predictions(gold, n_scenes)

    rng = random.Random(0)
    random_runs = [
        evaluate(
            {m: [window(rng.randrange(n_scenes[m]), n_scenes[m]) for _ in TP_NAMES] for m in gold},
            gold,
            n_scenes,
        )
        for _ in range(1000)
    ]
    random_mean = {
        key: sum(run[key] for run in random_runs) / len(random_runs) for key in ("TA", "PA", "D")
    }
    random_mean["movies"] = len(gold)

    results = {
        "random (mean of 1000 runs)": random_mean,
        **{name: evaluate(preds, gold, n_scenes) for name, preds in fixed.items()},
    }

    print(f"{'baseline':38s} {'TA':>6s} {'PA':>6s} {'D':>6s}")
    for name, r in results.items():
        print(f"{name:38s} {r['TA']:6.2f} {r['PA']:6.2f} {r['D']:6.2f}")
    print("\nmean gold positions:", [round(p, 3) for p in mean_gold_positions(gold, n_scenes)])

    out = ROOT / "results" / "baselines" / "position_baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
