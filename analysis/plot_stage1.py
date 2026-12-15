"""Figures for the closed-loop comparison, from the JSON that analysis/paired_summary.py prints.

    python analysis/plot_stage1.py results/stage1_libero_spatial.json --out results/figures
    python analysis/plot_stage1.py results/stage1_libero_spatial.json --out results/figures \\
        --subset stage1_50      # one of the summary's fixed episode sets; files get that suffix

Writes two PNGs:
  success.png  success rate of each arm with its 95% Wilson interval
  paired.png   each arm minus the dense model on the same episodes, with the one-sided 95% bootstrap
               bounds, the zero line and the -5 point non-inferiority margin
Every row is labelled with the number of episodes (or pairs) behind it. With --subset, only the arms
that ran every episode of that set are drawn, so all rows of a figure cover the same episodes.
The input is the committed summary, not the per-episode files (CLAUDE.md rule 7).
"""

import argparse
import json
from pathlib import Path

ARMS = {  # display order and names
    "r0": "Dense (bf16)",
    "rtn4": "RTN 4-bit",
    "gptq4": "GPTQ 4-bit",
    "svd-w4": "SVD rank 99",
    "wsvd-w4": "Whitened SVD rank 99",
}
INK, MUTED, GRID, SERIES = "#191919", "#666666", "#e4e4e4", "#257de0"
MARGIN = -5.0  # points


def success_rows(summary: dict) -> list[dict]:
    """One row per arm present, in display order: name, episodes, rate and interval in percent."""
    return [
        {
            "arm": arm,
            "name": f"{name}  (n = {s['episodes']})",
            "episodes": s["episodes"],
            "rate": 100 * s["success_rate"],
            "low": 100 * s["wilson95"][0],
            "high": 100 * s["wilson95"][1],
        }
        for arm, name in ARMS.items()
        if (s := summary["arms"].get(arm)) and s["episodes"]
    ]


def paired_rows(summary: dict) -> list[dict]:
    """One row per compressed arm present: difference against r0 and its bounds, in points."""
    return [
        {
            "arm": arm,
            "name": f"{name}  (n = {c['pairs']})",
            "pairs": c["pairs"],
            "difference": 100 * c["difference"],
            "low": 100 * c["lower95_one_sided"],
            "high": 100 * c["upper95_one_sided"],
        }
        for arm, name in ARMS.items()
        if (c := summary["paired_vs_r0"].get(arm))
    ]


def complete(subset: dict) -> dict:
    """The subset with only the arms that ran all of its episodes, so every row covers the same set."""
    full = len(subset["tasks"]) * subset["init_states"]
    arms = {a: s for a, s in subset["arms"].items() if s["episodes"] == full}
    paired = {a: c for a, c in subset["paired_vs_r0"].items() if a in arms and c["pairs"] == full}
    return subset | {"arms": arms, "paired_vs_r0": paired}


def _axes(rows: list[dict], title: str, xlabel: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.62 * len(rows) + 1.7), dpi=200)
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK)
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    return fig, ax


def _interval(ax, y: int, low: float, mid: float, high: float, color: str) -> None:
    ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.plot([mid], [y], "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=3)


def plot_success(summary: dict, path: Path) -> list[dict]:
    rows = success_rows(summary)
    fig, ax = _axes(
        rows,
        f"Closed-loop success, {summary['suite']}{summary.get('label', '')}",
        "Success rate (%), with 95% Wilson interval",
    )
    for y, r in enumerate(rows):
        _interval(ax, y, r["low"], r["rate"], r["high"], MUTED if r["arm"] == "r0" else SERIES)
        ax.annotate(
            f"{r['rate']:.0f}%",
            (r["high"], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            color=INK,
        )
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    fig.tight_layout()
    fig.savefig(path)
    return rows


def plot_paired(summary: dict, path: Path) -> list[dict]:
    rows = paired_rows(summary)
    fig, ax = _axes(
        rows,
        f"Arm minus dense on the same episodes, {summary['suite']}{summary.get('label', '')}",
        "Arm minus dense (points), with one-sided 95% bootstrap bounds",
    )
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    ax.axvline(MARGIN, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        "margin, -5",
        (MARGIN, -0.6),
        xytext=(-4, -2),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9,
        color=MUTED,
    )
    for y, r in enumerate(rows):
        _interval(ax, y, r["low"], r["difference"], r["high"], SERIES)
        ax.annotate(
            "0" if round(r["difference"]) == 0 else f"{r['difference']:+.0f}",
            (r["high"], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            color=INK,
        )
    left = min([r["low"] for r in rows] + [MARGIN]) - 8
    right = max([r["high"] for r in rows] + [0.0]) + 10
    ax.set_xlim(left, right)
    fig.tight_layout()
    fig.savefig(path)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summary", type=Path, help="JSON printed by analysis/paired_summary.py")
    parser.add_argument("--out", type=Path, required=True, help="folder for the PNGs")
    parser.add_argument("--subset", help="a key of the summary's 'subsets', e.g. stage1_50")
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    suffix = ""
    if args.subset:
        chosen = data["subsets"][args.subset]
        label = f": {len(chosen['tasks'])} tasks x {chosen['init_states']} initial states"
        data, suffix = complete(chosen) | {"suite": data["suite"], "label": label}, f"_{args.subset}"
    args.out.mkdir(parents=True, exist_ok=True)
    plot_success(data, args.out / f"success{suffix}.png")
    plot_paired(data, args.out / f"paired{suffix}.png")
    print(f"wrote success{suffix}.png and paired{suffix}.png in {args.out}")
