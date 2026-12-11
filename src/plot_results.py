"""Draw docs/results.png (the README chart) from the saved confirmatory runs in results/.

    pip install matplotlib        # only needed to redraw the chart
    python src/plot_results.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
OUT = Path("docs/results.png")
VIEWS = [("test2_all", "All franchises"), ("test2_tail300", "Top 300 removed"), ("test2_tail1000", "Top 1,000 removed")]
METHODS = [
    ("popularity", "Popularity"),
    ("quality", "Community score alone"),
    ("minilm@center=1@knn=10@genre=1@pop=0.5", "Round 1 configuration"),
    ("minilm@center=1@knn=10@genre=1@pop=0.5@qual=2", "Current method"),
]
ACCENT, GREY, INK, QUIET = "#2b6cd4", "#b9b9b0", "#1f1f1f", "#6b6b6b"


def load():
    rows = []
    for name, label in VIEWS:
        data = json.loads((RESULTS / f"{name}.json").read_text())
        summary = data["summary"]
        hidden = summary[METHODS[0][0]]["trials"]
        for key, method in METHODS:
            mean, lo, hi = summary[key]["recall@10"]
            rows.append({"view": f"{label} ({hidden} hidden)", "method": method, "key": key,
                         "v": 100 * mean, "lo": 100 * lo, "hi": 100 * hi})
    return rows


def draw(rows, out=OUT):
    views = list(dict.fromkeys(r["view"] for r in rows))
    fig, ax = plt.subplots(figsize=(9, 6.4), dpi=150)
    y, ticks, labels = 0, [], []
    for view in views:
        group = [r for r in rows if r["view"] == view]
        ax.text(-0.5, y - 0.15, view, fontsize=11, fontweight="bold", color=INK, transform=ax.get_yaxis_transform(),
                ha="left", va="bottom")
        y -= 1
        base = next(r for r in group if r["key"] == "popularity")
        top_y = y
        for r in group:
            main = r["key"] == METHODS[-1][0]
            c = ACCENT if main else GREY
            ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(r["v"], y, "o", color=c, ms=7)
            ax.text(r["hi"] + 0.6, y, f"{r['v']:.1f}%", va="center", fontsize=9,
                    color=INK if main else QUIET, fontweight="bold" if main else "normal")
            ticks.append(y)
            labels.append(r["method"])
            y -= 1
        ax.plot([base["v"]] * 2, [top_y + 0.4, y + 0.6], color=QUIET, lw=1, ls=(0, (3, 3)))
        y -= 0.8
    ax.set_yticks(ticks, labels)
    for t, lab in zip(ax.get_yticklabels(), labels):
        t.set_color(INK if lab == METHODS[-1][1] else QUIET)
        t.set_fontweight("bold" if lab == METHODS[-1][1] else "normal")
    ax.set_xlim(0, 32)
    ax.set_xticks(range(0, 31, 10), [f"{t}%" for t in range(0, 31, 10)])
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Ties popularity on the full catalog, ahead once popular titles are removed",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.02, 0.925, "Recall@10 with 95% intervals; third user set (25 users), run once. Dashed line = popularity.",
             fontsize=9, color=QUIET)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    draw(load())
    print(f"Wrote {OUT}")
