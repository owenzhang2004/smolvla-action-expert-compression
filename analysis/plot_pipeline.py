"""The pipeline diagram for the slides: calibrate, build an arm, run episodes, analyse.

    python analysis/plot_pipeline.py            # writes results/figures/pipeline.png

A drawing, not a result: the only numbers on it are the byte counts and the matched rank, which come
from `aec.compress.storage`, and the harness constants.
"""

import argparse
from pathlib import Path

from aec.compress.storage import MLPDims, matched_rank, mlp_lowrank_bytes, mlp_quant_bytes

INK, LINE, BAND = "#1f2933", "#52606d", "#f5f7fa"
FILLS = {"data": "#e6f0fa", "code": "#ffffff", "arm": "#fdf3d7", "out": "#e3f4e8"}
LANES = [  # (bottom, top, title, subtitle)
    (7.25, 8.85, "1  Calibrate", "once"),
    (4.95, 7.05, "2  Build the arm", "once per job"),
    (1.95, 4.75, "3  Run episodes", "closed loop"),
    (0.15, 1.75, "4  Analyse", "after all jobs"),
]


def draw(path: Path, bits: int = 4, max_steps: int = 280, resamples: int = 10_000) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    d = MLPDims()
    rank = matched_rank(d, bits)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=200)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]

    for bottom, top, title, subtitle in LANES:
        ax.add_patch(
            FancyBboxPatch(
                (0.15, bottom),
                15.7,
                top - bottom,
                boxstyle="round,pad=0,rounding_size=0.08",
                fc=BAND,
                ec="#d9e2ec",
                lw=1,
            )
        )
        ax.text(0.35, (bottom + top) / 2 + 0.16, title, fontsize=13, weight="bold", color=INK, va="center")
        ax.text(0.35, (bottom + top) / 2 - 0.2, subtitle, fontsize=10.5, color=LINE, va="center")

    def box(
        x0: float,
        x1: float,
        y: float,
        h: float,
        text: str,
        kind: str = "code",
        size: float = 10.5,
        bold: str = "",
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y - h / 2),
                x1 - x0,
                h,
                boxstyle="round,pad=0,rounding_size=0.07",
                fc=FILLS[kind],
                ec=LINE,
                lw=1.2,
            )
        )
        if bold:
            ax.text(
                (x0 + x1) / 2,
                y + h / 2 - 0.2,
                bold,
                fontsize=size,
                weight="bold",
                color=INK,
                ha="center",
                va="center",
            )
            ax.text(
                (x0 + x1) / 2,
                y - 0.14,
                text,
                fontsize=size - 0.5,
                color=INK,
                ha="center",
                va="center",
                linespacing=1.35,
            )
        else:
            ax.text(
                (x0 + x1) / 2, y, text, fontsize=size, color=INK, ha="center", va="center", linespacing=1.35
            )

    def arrow(
        points: list[tuple[float, float]],
        label: str = "",
        at: tuple[float, float] | None = None,
        dashed: bool = False,
    ) -> None:
        style = (0, (4, 3)) if dashed else "solid"
        xs, ys = zip(*points[:-1], strict=True) if len(points) > 2 else ((), ())
        if len(points) > 2:
            ax.plot(list(xs), list(ys), color=LINE, lw=1.3, ls=style, solid_capstyle="round")
        ax.annotate(
            "",
            xy=points[-1],
            xytext=points[-2],
            arrowprops={
                "arrowstyle": "-|>",
                "color": LINE,
                "lw": 1.3,
                "ls": style,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        if label and at:
            ax.text(
                *at,
                label,
                fontsize=9.5,
                color=LINE,
                ha="center",
                va="center",
                style="italic",
                bbox={"fc": BAND, "ec": "none", "pad": 1.5},
            )

    # 1. Calibrate
    y = 8.05
    box(
        2.6,
        5.7,
        y,
        1.05,
        "256 frames from 30 tasks\noutside the evaluated suite",
        "data",
        bold="Recorded demonstrations",
    )
    box(
        6.3,
        9.7,
        y,
        1.05,
        "dense model; record the input\nof every action-expert MLP",
        bold="capture_activations.py",
    )
    box(
        10.3,
        13.7,
        y,
        1.05,
        "480 x 480 and 1280 x 1280,\none pair per layer (32 layers)",
        "out",
        bold="Moments  XᵀX",
    )
    arrow([(5.7, y), (6.3, y)])
    arrow([(9.7, y), (10.3, y)])

    # 2. Build the arm
    y = 6.0
    box(2.6, 4.5, y, 1.0, "dense, 16-bit\nweights", "data", bold="Pinned checkpoint")
    box(5.1, 10.5, y, 1.75, "", "arm")
    ax.text(
        7.8,
        y + 0.62,
        "apply.py: compress the 32 MLP blocks (gate, up, down)",
        fontsize=10.5,
        weight="bold",
        color=INK,
        ha="center",
        va="center",
    )
    rows = [
        ("r0", "dense baseline, weights unchanged", ""),
        ("rtn4, gptq4", f"{bits} bits per weight", f"{mlp_quant_bytes(d, bits):,} B per block"),
        ("svd-w4, wsvd-w4", f"rank {rank} factors", f"{mlp_lowrank_bytes(d, rank):,} B per block"),
    ]
    for i, (arm, what, size) in enumerate(rows):
        yy = y + 0.2 - 0.36 * i
        ax.text(5.3, yy, arm, fontsize=10, color=INK, va="center", family="monospace")
        ax.text(7.25, yy, what, fontsize=10, color=INK, va="center")
        ax.text(10.35, yy, size, fontsize=10, color=INK, va="center", ha="right")
    box(
        11.1,
        13.5,
        y,
        1.3,
        "equal the byte formula?\nrebuild dense weights,\nwrite back into the model",
        bold="Check stored bytes",
        size=10,
    )
    box(14.1, 15.7, y, 1.0, "same code,\nnew weights", "out", bold="Policy for arm")
    arrow([(4.5, y), (5.1, y)])
    arrow([(10.5, y), (11.1, y)])
    arrow([(13.5, y), (14.1, y)])
    arrow([(12.0, 7.525), (12.0, 7.15), (9.6, 7.15), (9.6, 6.875)], "gptq4 and wsvd-w4 only", (10.8, 7.15))

    # 3. Run episodes
    y = 3.1
    box(2.6, 4.7, y, 1.0, "to initial state k\nof task t", bold="Reset simulator")
    box(5.3, 7.7, y, 1.0, "camera images,\ninstruction, robot state", "data", bold="Observation")
    box(8.3, 10.7, y, 1.0, "10 denoising steps\ngive one action", "arm", bold="Policy")
    box(11.3, 13.3, y, 1.0, "LIBERO applies\nthe action", bold="Simulator step")
    box(13.9, 15.7, y, 1.0, f"success, or fail\nat {max_steps} steps", "out", bold="Episode record")
    box(5.0, 7.9, 4.3, 0.6, "Noise = f(seed, episode, step)", "data", size=10)
    for a, b in ((4.7, 5.3), (7.7, 8.3), (10.7, 11.3), (13.3, 13.9)):
        arrow([(a, y), (b, y)])
    arrow([(7.9, 4.3), (9.0, 4.3), (9.0, 3.6)])
    arrow([(14.9, 5.5), (14.9, 4.3), (10.0, 4.3), (10.0, 3.6)])
    arrow(
        [(12.3, 2.6), (12.3, 2.2), (6.5, 2.2), (6.5, 2.6)],
        "new camera images: the model acts on the result of its own actions",
        (9.4, 2.2),
    )

    # 4. Analyse
    y = 0.95
    box(2.6, 5.0, y, 1.0, "one file per arm,\none line per episode", "data", bold="Episode records")
    box(5.6, 8.7, y, 1.0, "across arms by\n(task, initial state)", bold="Match episodes")
    box(9.3, 12.6, y, 1.0, f"bounds from {resamples:,} resamples\nwithin each task", bold="Arm minus dense")
    box(13.2, 15.7, y, 1.0, "non-inferior, futile\nor undecided", "out", bold="Summary and figures")
    for a, b in ((5.0, 5.6), (8.7, 9.3), (12.6, 13.2)):
        arrow([(a, y), (b, y)])
    arrow([(14.8, 2.6), (14.8, 1.85), (3.8, 1.85), (3.8, 1.45)])

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("results/figures/pipeline.png"))
    print(draw(parser.parse_args().out))
