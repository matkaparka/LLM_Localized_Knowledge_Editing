"""Run python figures.py to regenerate Fig1.pdf and Fig2.pdf from figure_counts.csv.

To refresh the counts from the accompanying analysis package first, use
python figures.py --tables <directory containing fresh_performance.csv and routing.csv>
The input CSV records integer counts. Blank KT cells indicate an unevaluated
retrieval-only condition. Requires Python 3.10+ and Matplotlib (tested on 3.11.2).
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COUNTS = HERE / "figure_counts.csv"
STREAMS = [f"T{i}" for i in range(6)]
SYSTEMS = {"bge_790": "bge", "mp_800": "fixed_mp080", "mp_754": "transfer_mp0754"}
LABELS = ["BGE 0.790", "MPNet 0.800", "MPNet 0.754"]
INK, LIGHT, GRID = "#142C3A", "#607280", "#DCE3E8"
BLUE, RUST, TEAL = "#006BA6", "#A8440B", "#006D67"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": LIGHT, "ytick.color": INK,
    "pdf.fonttype": 42, "pdf.use14corefonts": False,
    "axes.unicode_minus": True, "savefig.facecolor": "white",
})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def refresh(folder):
    fresh = {(r["arm"], r["stream"]): r for r in read(folder / "fresh_performance.csv")}
    routing = {(r["config"], r["stream"], r["kind"]): r
               for r in read(folder / "routing.csv") if r["prefix"] == "contextual"}
    rows = []
    for policy, arm in {"kt": "kt", **SYSTEMS}.items():
        for s in STREAMS:
            f = fresh[arm, s]
            n = int(f["n"])
            scores = [n * float(f[w]) / 100 for w in ("reph", "contextual")]
            assert all(abs(round(x) - x) < 1e-6 for x in scores)
            row = [policy, s, n, *map(round, scores)]
            if policy == "kt":
                rows.append(row + [""] * 4)
                continue
            new = routing[policy, s, "edit"]
            old = routing[policy, s, "loc"]
            assert n == int(new["n"]) and row[-1] == int(new["count_full_correct"])
            assert int(old["count_base_correct"]) == int(old["n"])
            rows.append(row + [new["count_body_correct"], old["n"],
                               old["count_full_damage"], old["count_body_damage"]])
    with COUNTS.open("w", encoding="ascii", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["policy", "stream", "n_edit", "ordinary_correct", "contextual_correct",
                         "body_contextual_correct", "n_old_contextual", "full_old_errors", "body_old_errors"])
        writer.writerows(rows)


def load():
    rows = {(r["policy"], r["stream"]): {k: int(v) for k, v in r.items()
            if k not in ("policy", "stream") and v} for r in read(COUNTS)}
    assert len(rows) == 24 and all(r["n_edit"] == 240 for r in rows.values())
    for policy in SYSTEMS:
        assert sum(rows[policy, s]["n_old_contextual"] for s in STREAMS) == 2111
    return rows


def save(fig, name):
    fig.savefig(HERE / name, metadata={"CreationDate": None, "ModDate": None,
                                      "Creator": "Matplotlib", "Author": None})
    plt.close(fig)


def axes_style(ax, limits, ticks):
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#A7B5BD")
    ax.spines["bottom"].set_linewidth(0.7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.tick_params(length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8.4)


def marker(shape, edge, face, size):
    return dict(marker=shape, markeredgecolor=edge, markerfacecolor=face,
                markersize=size, markeredgewidth=1.15, linestyle="none")


def legend(fig, items, y):
    handles = [Line2D([], [], label=label, **style) for label, style in items]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               frameon=False, fontsize=8.9, ncol=2, borderaxespad=0, handletextpad=0.4,
               handlelength=1.2, columnspacing=2.3)


def label(ax, x, y, text, dx, color=INK, bold=False):
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points",
                va="center", ha="right" if dx < 0 else "left", fontsize=8.6,
                color=color, weight="bold" if bold else "normal", clip_on=False,
                bbox={"facecolor": "#EFF4F7" if bold and y == 0 and color != TEAL else "white",
                      "edgecolor": "none", "pad": 0.75})


def figure_one(data):
    def shift(row):
        return 100 * (row["contextual_correct"] - row["ordinary_correct"]) / row["n_edit"]

    def effects(policy):
        values = [shift(data[policy, s]) - shift(data["kt", s]) for s in STREAMS]
        return values + [mean(values)]

    bge, mpnet = effects("bge_790"), effects("mp_800")
    assert math.isclose(bge[-1], 3.68, abs_tol=0.005)
    assert math.isclose(mpnet[-1], -12.01, abs_tol=0.005)
    fig = plt.figure(figsize=(155 / 25.4, 87 / 25.4))
    ax = fig.add_axes([0.11, 0.187, 0.872, 0.689])
    axes_style(ax, (-23.1, 9.1), [-20, -15, -10, -5, 0, 5])
    ax.set_ylim(-0.56, 6.55)
    ax.set_yticks(range(6, -1, -1), STREAMS + ["Mean"])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.axhspan(-0.53, 0.53, facecolor="#EFF4F7", zorder=0)
    ax.axvline(0, lw=1, color=LIGHT, zorder=1)
    left = marker("s", RUST, "white", 5.3)
    right = marker("o", BLUE, BLUE, 5.1)
    legend(fig, [("MPNet 0.800 vs KT (descriptive)", left),
                 ("BGE 0.790 vs KT (primary)", right)], 0.993)
    for y, x1, x2 in zip(range(6, -1, -1), mpnet, bge):
        ax.plot([x1, x2], [y, y], color="#ABBBC6", linewidth=1.1 if y else 1.5)
        for x, style, dx, col in [(x1, left, -6, RUST), (x2, right, 6, BLUE)]:
            ax.plot(x, y, **style)
            label(ax, x, y, f"{x:+.2f}".replace("-", "\N{MINUS SIGN}"), dx, col, y == 0)
    ax.set_xlabel("Change in the accuracy gap after adding context (percentage points)", labelpad=6)
    save(fig, "Fig1.pdf")


def figure_two(data):
    def pair(policy, old):
        group = [data[policy, s] for s in STREAMS]
        rates = ("full_old_errors", "body_old_errors") if old else (
                 "contextual_correct", "body_contextual_correct")
        divisor = "n_old_contextual" if old else "n_edit"
        return [mean(100 * r[key] / r[divisor] for r in group) for key in rates]

    fig = plt.figure(figsize=(155 / 25.4, 62 / 25.4))
    full = marker("o", LIGHT, "white", 6.7)
    body = marker("o", TEAL, TEAL, 3.5)
    legend(fig, [("Retrieve with full question", full), ("Retrieve with body only", body)], 0.998)
    for old, (left, width) in enumerate([(0.201, 0.387), (0.688, 0.294)]):
        ax = fig.add_axes([left, 0.18, width, 0.512])
        ax.set_ylim(-0.51, 2.55)
        ax.set_yticks([2, 1, 0], [] if old else LABELS)
        if old:
            axes_style(ax, (-0.21, 3.89), [0, 1, 2, 3])
            ax.axvline(2, color=RUST, linewidth=1.1, dashes=(3, 2))
            ax.text(2, 2.65, "2% limit", fontsize=8.1, va="bottom", ha="center", color=RUST)
            title = "(b) Old damage (%)"
        else:
            axes_style(ax, (72, 100.8), [75, 80, 85, 90, 95, 100])
            title = "(a) Edit accuracy (%)"
        ax.set_title(title, weight="bold", fontsize=9.5, pad=15)
        for y, policy in zip([2, 1, 0], SYSTEMS):
            x1, x2 = pair(policy, old)
            ax.plot([x1, x2], [y, y], color="#9FB0BB", lw=1.4)
            ax.plot(x1, y, **full)
            ax.plot(x2, y, **body)
            if x1 != x2:
                label(ax, x1, y, f"{x1:.2f}", -6, INK)
            label(ax, x2, y, f"{x2:.2f}", 5, TEAL, True)
    save(fig, "Fig2.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    if args.tables:
        refresh(args.tables)
    inputs = load()
    figure_one(inputs)
    figure_two(inputs)
