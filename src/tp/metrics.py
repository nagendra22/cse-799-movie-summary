"""Turning-point metrics, matching GraphTP's modules/evaluation.py.

A prediction for one turning point is a set of scene numbers. GraphTP predicts
three consecutive scenes per turning point (its top scene and both neighbours),
so `window()` reproduces that for a single predicted scene.

Total Agreement (TA):   share of gold scenes that were predicted.
Partial Agreement (PA): share of turning points with at least one gold scene predicted.
Distance (D):           closest gap between predicted and gold scenes, divided by
                        the movie's scene count, averaged over turning points.
All three are returned as percentages. Higher is better for TA and PA, lower for D.
"""


def window(scene, n_scenes, size=3):
    """Consecutive scenes centred on `scene`, shifted to stay inside the movie."""
    size = min(size, n_scenes)
    start = scene - size // 2
    start = max(0, min(start, n_scenes - size))
    return list(range(start, start + size))


def evaluate(predictions, gold, n_scenes):
    """Score predictions against gold labels.

    predictions: {movie: [scenes_tp1, ..., scenes_tp5]}
    gold:        {movie: [scenes_tp1, ..., scenes_tp5]}
    n_scenes:    {movie: scene count}
    Every movie in `predictions` must be in `gold`.
    """
    gold_scenes = 0
    gold_scenes_hit = 0
    tps = 0
    tps_hit = 0
    distances = []

    for movie, movie_preds in predictions.items():
        movie_gold = gold[movie]
        if len(movie_preds) != len(movie_gold):
            raise ValueError(f"{movie}: expected {len(movie_gold)} turning points")
        for pred, true in zip(movie_preds, movie_gold):
            pred = set(pred)
            if not pred:
                raise ValueError(f"{movie}: empty prediction for a turning point")
            gold_scenes += len(true)
            gold_scenes_hit += sum(1 for s in true if s in pred)
            closest = min(abs(p - t) for p in pred for t in true)
            tps += 1
            tps_hit += closest == 0
            distances.append(closest / n_scenes[movie])

    return {
        "TA": 100 * gold_scenes_hit / gold_scenes,
        "PA": 100 * tps_hit / tps,
        "D": 100 * sum(distances) / len(distances),
        "movies": len(predictions),
    }
