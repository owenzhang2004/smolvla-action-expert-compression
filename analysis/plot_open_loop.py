"""Figure of the open-loop comparison: layer output error against stored bytes, four methods.

    python analysis/plot_open_loop.py analysis/outputs/expert_output_error.json \
        --out results/figures/open_loop.png

Reads the JSON written by analysis/expert_output_error.py (any of its variants). Two panels, gate+up
and down; one line per method, mean over the expert layers at each byte point; logarithmic error
axis because the methods differ by two orders of magnitude.
"""

import argparse
import json
from pathlib import Path

METHODS = {  # fixed order and colors (color follows the method, not its rank)
    "svd": ("#257de0", "SVD"),
    "wsvd": ("#f47230", "Whitened SVD"),
    "rtn": ("#00b894", "RTN"),
    "gptq": ("#6a4ce2", "GPTQ"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
PANELS = (("gate_up", "gate + up"), ("down", "down"))


def curves(result: dict) -> dict:
    """{panel: {method: [mean error at each byte point]}}, byte points in the file's order."""
    layers = list(result["layers"].values())
    return {
        name: {
            m: [
                sum(lay[str(p["bits"])][m][name] for lay in layers) / len(layers)
                for p in result["byte_points"]
            ]
            for m in METHODS
        }
        for name, _ in PANELS
    }


def plot(result: dict, path: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = curves(result)
    points = result["byte_points"]
    x = list(range(len(points)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200, sharey=True)
    fig.suptitle(
        "Layer output error at matched bytes (lower is better)", x=0.02, ha="left", fontsize=13, color=INK
    )
    for ax, (name, title) in zip(axes, PANELS, strict=True):
        for m, (color, label) in METHODS.items():
            ys = data[name][m]
            ax.plot(x, ys, color=color, linewidth=2, marker="o", markersize=6, label=label)
            ax.annotate(
                label, (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=10, color=INK,
            )  # fmt: skip
        ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(x, [f"{p['bits']}-bit\nrank {p['matched_rank']}" for p in points], fontsize=9)
        ax.set_xlim(-0.3, len(x) - 1 + 1.5)
        ax.set_xlabel(
            "Byte point: quantization bits, and the SVD rank at the same bytes", fontsize=10, color=MUTED
        )
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=MUTED, which="both")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Relative output error (log scale)", fontsize=10, color=MUTED)
    axes[0].legend(loc="lower left", frameon=False, fontsize=10, labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.result.read_text()), args.out)
    print(f"wrote {args.out}")
