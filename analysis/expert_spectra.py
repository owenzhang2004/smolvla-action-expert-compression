"""How much of each expert MLP matrix a rank-r copy keeps: the weight spectrum and the whitened one.

For the two factorizations of an MLP block (gate + up stacked, 2560 x 480; down, 480 x 1280) and
each of the 32 layers:
  weight    singular values of W. Keeping the top r keeps sum_{i<=r} s_i^2 / sum s_i^2 of the weight
            energy ||W||_F^2 (plain SVD's best case).
  whitened  singular values of W S, with S S^T = X^T X of the captured inputs (compress/whiten.py).
            The same ratio is the share of the OUTPUT energy ||W X||_F^2 a rank-r layer can keep.
A flat spectrum (energy spread over all directions) is what makes low rank expensive.

    python analysis/expert_spectra.py --moments <moments.pt>
    # writes analysis/outputs/expert_spectra.{json,txt} and results/figures/spectra.png

In-sample: the whitened spectrum is computed on the frames it is evaluated on.
"""

import argparse
import json
from pathlib import Path

import torch

from aec.compress.storage import MLPDims, byte_points
from aec.compress.whiten import whitened_spectrum

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIGURE = Path(__file__).resolve().parents[1] / "results" / "figures" / "spectra.png"
GROUPS = {"gate_up": ("gate", "up"), "down": ("down",)}
LEVELS = (0.5, 0.9, 0.99)


def kept_energy(sigma: torch.Tensor) -> torch.Tensor:
    """kept[r] = share of the total energy in the r largest singular values, r = 0 .. len(sigma)."""
    e = sigma.double() ** 2
    return torch.cat([torch.zeros(1, dtype=torch.float64), e.cumsum(0) / e.sum()])


def rank_for(kept: torch.Tensor, level: float) -> int:
    """The smallest rank that keeps at least `level` of the energy."""
    return int((kept >= level - 1e-12).nonzero()[0])


def block_spectra(ws: dict, moments: dict) -> dict:
    """{"gate_up" | "down": {"weight": kept curve, "whitened": kept curve}} for one MLP block."""
    out = {}
    for name, members in GROUPS.items():
        mats = {n: ws[n] for n in members}
        stacked = torch.cat([m.detach().double() for m in mats.values()])
        out[name] = {
            "weight": kept_energy(torch.linalg.svdvals(stacked)),
            "whitened": kept_energy(whitened_spectrum(mats, moments[name])),
        }
    return out


def summarize(curves: list[dict], ranks: list[int]) -> dict:
    """Mean, min and max over layers of the kept share at each rank, and the rank each level needs."""
    out = {}
    for name in GROUPS:
        out[name] = {}
        for kind in ("weight", "whitened"):
            stack = torch.stack([c[name][kind] for c in curves])
            out[name][kind] = {
                "kept_at_rank": {
                    str(r): [float(stack[:, r].mean()), float(stack[:, r].min()), float(stack[:, r].max())]
                    for r in ranks
                },
                "rank_for": {
                    str(level): [
                        sum(rank_for(c, level) for c in stack) / len(stack),
                        min(rank_for(c, level) for c in stack),
                        max(rank_for(c, level) for c in stack),
                    ]
                    for level in LEVELS
                },
                "mean_curve": [round(float(x), 5) for x in stack.mean(0)],
            }
    return out


def run(moments_path: Path) -> dict:
    from expert_weight_error import download, load_layers

    moments = torch.load(moments_path)
    layers = load_layers(download())
    curves = []
    for i, (_, ws) in layers.items():
        curves.append(block_spectra(ws, {"gate_up": moments["gate_up"][i], "down": moments["down"][i]}))
        print(f"layer {i} done", flush=True)
    points = byte_points()
    ranks = [p["matched_rank"] for p in points]
    return {"moments": moments["report"], "byte_points": points, "layers": len(curves)} | summarize(
        curves, ranks
    )


def format_table(result: dict) -> str:
    d = MLPDims()
    lines = [
        f"Share of energy a rank-r copy keeps, mean over the {result['layers']} expert layers "
        "(min to max in brackets).",
        "weight: share of ||W||^2 (plain SVD). whitened: share of the output ||W X||^2 on "
        f"{result['moments']['frames']} calibration frames (in-sample).",
        "",
    ]
    for name in GROUPS:
        lines.append(f"{name} (full rank {d.E}):   bits / rank" + f"{'weight':>24}{'whitened':>24}")
        for p in result["byte_points"]:
            r = str(p["matched_rank"])
            cells = [result[name][k]["kept_at_rank"][r] for k in ("weight", "whitened")]
            lines.append(
                f"                 {p['bits']:>10} / {r:<4}"
                + "".join(f"{f'{m:.3f} [{lo:.3f}, {hi:.3f}]':>24}" for m, lo, hi in cells)
            )
        for level in LEVELS:
            cells = [result[name][k]["rank_for"][str(level)] for k in ("weight", "whitened")]
            lines.append(
                f"   rank that keeps {level:.0%}".ljust(33)
                + "".join(f"{f'{m:.0f} [{lo}, {hi}]':>24}" for m, lo, hi in cells)
            )
        lines.append("")
    return "\n".join(lines)


def plot(result: dict, path: Path) -> None:
    """Two panels (gate+up, down): kept energy against rank, weight and whitened, rank 99 marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    series = {
        "weight": ("#257de0", "Weights (plain SVD)"),
        "whitened": ("#f47230", "Output on real inputs (whitened)"),
    }
    rank4 = next(p["matched_rank"] for p in result["byte_points"] if p["bits"] == 4)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200, sharey=True)
    fig.suptitle(
        "Energy kept by a rank-r copy of the expert MLP matrices", x=0.02, ha="left", fontsize=13, color=ink
    )
    for ax, (name, title) in zip(axes, (("gate_up", "gate + up"), ("down", "down")), strict=True):
        for kind, (color, label) in series.items():
            curve = result[name][kind]["mean_curve"]
            ax.plot(range(len(curve)), [100 * v for v in curve], color=color, linewidth=2, label=label)
            ax.plot(
                [rank4],
                [100 * curve[rank4]],
                "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
            )
            ax.annotate(
                f"{100 * curve[rank4]:.0f}%",
                (rank4, 100 * curve[rank4]),
                xytext=(8, -12 if kind == "whitened" else 6),
                textcoords="offset points",
                fontsize=10,
                color=ink,
            )
        ax.axvline(rank4, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(
            f"rank {rank4}", (rank4, 2), xytext=(6, 0), textcoords="offset points", fontsize=9, color=muted
        )
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("Rank kept (of 480)", fontsize=10, color=muted)
        ax.set_xlim(0, 480)
        ax.set_ylim(0, 102)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=muted)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Energy kept (%), mean of 32 layers", fontsize=10, color=muted)
    axes[1].legend(loc="lower right", frameon=False, fontsize=10, labelcolor=ink)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--moments", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.moments)
    (OUT_DIR / "expert_spectra.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT_DIR / "expert_spectra.txt").write_text(format_table(result))
    plot(result, FIGURE)
    print(format_table(result))
