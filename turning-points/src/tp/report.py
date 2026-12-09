"""Build report material from saved results: a results table and a position figure.

Run from the repo root:  PYTHONPATH=src python3 -m tp.report

Writes:
  results/tables/results.csv, results.md, results.tex
  results/tables/gold_positions.csv      (data behind the figure)
  results/figures/gold_positions.png
"""

import csv
import json
import statistics

from tp import TP_NAMES
from tp.baselines import THEORY_POSITIONS
from tp.data import ROOT, load_gold, load_movie
from tp.zero_shot import saved_summaries

RESULTS = ROOT / "results"
METRICS = ("TA", "PA", "D")

# Published numbers: GraphTP paper (Papalampidi et al., AAAI 2021), Table 2,
# five-fold cross-validation over the same 38 test movies.
PUBLISHED = [
    ("Theory position (paper)", "paper", 4.41, 6.32, 11.03),
    ("Distribution position (paper)", "paper", 5.59, 7.37, 10.74),
    ("TAM (paper)", "paper", 7.94, 9.47, 9.42),
    ("TAM + audiovisual (paper)", "paper", 7.36, 10.00, 10.01),
    ("GraphTP (paper)", "paper", 6.76, 10.00, 9.62),
    ("GraphTP + audiovisual (paper)", "paper", 9.12, 12.63, 9.77),
]

OURS_LABELS = {
    "random (mean of 1000 runs)": "Random scenes",
    "theory positions": "Theory position",
    "mean gold position (leave-one-out)": "Mean gold position (leave-one-out)",
}


def results_rows():
    """Rows of (method, source, TA, PA, D, intervals); intervals is None or
    {"TA": (low, high), ...} for methods scored here with a bootstrap."""
    rows = []
    baselines = json.loads((RESULTS / "baselines" / "position_baselines.json").read_text())
    for key, r in baselines.items():
        rows.append((OURS_LABELS.get(key, key), "baseline", r["TA"], r["PA"], r["D"], None))
    for s in saved_summaries():
        if s["missing"]:
            print(f"skipping {s['model']}: {len(s['missing'])} movies not scored yet")
            continue
        intervals = {m: tuple(s[f"{m}_ci95"]) for m in METRICS}
        rows.append((f"{s['model']}, zero-shot", "zero-shot", s["TA"], s["PA"], s["D"], intervals))
    return rows + [row + (None,) for row in PUBLISHED]


def write_tables(rows):
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "source"] + [f"{m}{suffix}" for m in METRICS
                                                 for suffix in ("", "_low", "_high")])
        for name, source, ta, pa, d, intervals in rows:
            cells = []
            for metric, value in zip(METRICS, (ta, pa, d)):
                low, high = intervals[metric] if intervals else ("", "")
                cells += [f"{value:.2f}"] + [f"{x:.2f}" if intervals else "" for x in (low, high)]
            writer.writerow([name, source] + cells)

    def cell(value, intervals, metric, open_="[", close="]"):
        if not intervals:
            return f"{value:.2f}"
        low, high = intervals[metric]
        return f"{value:.2f} {open_}{low:.2f}, {high:.2f}{close}"

    lines = ["| Method | Source | TA | PA | D |", "|---|---|---|---|---|"]
    for name, source, ta, pa, d, iv in rows:
        lines.append(f"| {name} | {source} | {cell(ta, iv, 'TA')} | {cell(pa, iv, 'PA')} "
                     f"| {cell(d, iv, 'D')} |")
    lines += ["", "Brackets are 95% bootstrap intervals over the 38 test movies."]
    (out / "results.md").write_text("\n".join(lines) + "\n")

    tex = [
        "% Requires \\usepackage{booktabs}. Brackets: 95% bootstrap intervals over movies.",
        "\\begin{tabular}{llll}",
        "\\toprule",
        "Method & TA $\\uparrow$ & PA $\\uparrow$ & D $\\downarrow$ \\\\",
        "\\midrule",
    ]
    previous = None
    for name, source, ta, pa, d, iv in rows:
        if previous and source != previous:
            tex.append("\\midrule")
        previous = source
        name = name.replace(" (paper)", "").replace("&", "\\&")
        cells = [cell(v, iv, m, "{\\scriptsize [", "]}") for m, v in zip(METRICS, (ta, pa, d))]
        tex.append(f"{name} & {' & '.join(cells)} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (out / "results.tex").write_text("\n".join(tex) + "\n")
    return out


def gold_positions():
    """One row per (movie, turning point): mean gold scene as a fraction of the movie."""
    gold = load_gold()
    rows = []
    for movie in sorted(gold):
        n = len(load_movie(movie)["scenes"])
        for k, scenes in enumerate(gold[movie]):
            rows.append((movie, TP_NAMES[k], n, sum(scenes) / len(scenes) / (n - 1)))
    return rows


def write_positions_csv(rows):
    path = RESULTS / "tables" / "gold_positions.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["movie", "turning_point", "n_scenes", "relative_position"])
        for movie, tp, n, pos in rows:
            writer.writerow([movie, tp, n, f"{pos:.4f}"])
    return path


def plot_positions(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)

    for k, name in enumerate(TP_NAMES):
        y = len(TP_NAMES) - 1 - k
        xs = sorted(100 * pos for _, tp, _, pos in rows if tp == name)
        # Spread tied points vertically so every movie stays visible.
        offsets = [((i % 5) - 2) * 0.07 for i in range(len(xs))]
        ax.scatter(xs, [y + o for o in offsets], s=22, color=blue, alpha=0.55,
                   linewidths=0, zorder=3)
        median = statistics.median(xs)
        ax.plot([median, median], [y - 0.32, y + 0.32], color=ink, lw=2, zorder=4)
        theory = 100 * THEORY_POSITIONS[k]
        ax.plot([theory, theory], [y - 0.32, y + 0.32], color=ink, lw=1.2,
                linestyle=(0, (2, 2)), zorder=4)
        ax.text(101.5, y, f"median {median:.0f}%", va="center", ha="left",
                fontsize=8, color=muted)

    ax.set_yticks(range(len(TP_NAMES)))
    ax.set_yticklabels(TP_NAMES[::-1], fontsize=9, color=ink)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(TP_NAMES) - 0.4)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 10)], fontsize=8, color=muted)
    ax.set_xlabel("Position in screenplay (share of scenes)", fontsize=9, color=ink)
    ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=blue, alpha=0.55,
                   markersize=5, label="one movie (gold)"),
        plt.Line2D([], [], color=ink, lw=2, label="median of gold"),
        plt.Line2D([], [], color=ink, lw=1.2, linestyle=(0, (2, 2)),
                   label="position from theory"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3,
              frameon=False, fontsize=8, handlelength=1.6)

    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gold_positions.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    tables = write_tables(results_rows())
    rows = gold_positions()
    positions = write_positions_csv(rows)
    figure = plot_positions(rows)
    for path in (tables / "results.csv", tables / "results.md", tables / "results.tex",
                 positions, figure):
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
