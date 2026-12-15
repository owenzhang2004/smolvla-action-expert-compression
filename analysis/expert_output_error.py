"""Relative output error of RTN, GPTQ, plain SVD and whitened SVD on the expert MLPs' real inputs.

Open loop. `expert_weight_error.py` measures ||W - W_hat||; this measures what the next layer
receives, on the calibration inputs captured by scripts/capture_activations.py:

    e = ||(W - W_hat) X||_F / ||W X||_F = sqrt(tr(D C D^T) / tr(W C W^T)),   D = W - W_hat, C = X^T X.

Per layer and byte point of `python -m aec.compress.storage`, for the two inputs of the MLP block:
  gate_up  gate and up together (they read the same 480-wide vector)
  down     down alone (it reads the 1280-wide vector)
Methods: rtn and gptq at b bits (same bytes); svd and wsvd (activation-whitened, P2) at the matched
rank (same bytes as each other, at most the quantized bytes).

Limits: every layer's inputs come from the uncompressed model, so error building up from layer to
layer is not included; and each matrix is scored alone, before the gate's nonlinearity. Open-loop
error does not predict closed-loop success (course-design.md section 8; ledger C25).

    python analysis/expert_output_error.py --moments <moments.pt>
    # writes analysis/outputs/expert_output_error.{json,txt}

With `--score <other.pt> --tag <name>`, GPTQ and whitened SVD are still fitted on `--moments`, and
every method is scored on the inputs of the other capture (held-out frames, or another suite's).
That writes expert_output_error_<name>.{json,txt}.
"""

import argparse
import json
from pathlib import Path

import torch

from aec.compress.gptq import quantize_gptq
from aec.compress.rtn import quantize_rtn
from aec.compress.storage import MLPDims, byte_points
from aec.compress.svd import truncated_svd
from aec.compress.whiten import output_error, whitened_svd

METHODS = ("rtn", "gptq", "svd", "wsvd")
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def block_errors(
    ws: dict, moments: dict, bits: int, rank: int, d: MLPDims = MLPDims(), score: dict | None = None
) -> dict:
    """{method: {"gate_up": e, "down": e}} for one MLP block at one byte point.

    GPTQ and whitened SVD are fitted on `moments`; the error is measured on `score` (the same
    moments when not given, which is in-sample for those two methods).
    """
    score = moments if score is None else score
    inputs = {
        "gate_up": (("gate", "up"), moments["gate_up"], d.group_E),
        "down": (("down",), moments["down"], d.group_F),
    }
    out = {m: {} for m in METHODS}
    for name, (members, c, group) in inputs.items():
        mats = {n: ws[n] for n in members}
        approx = {
            "rtn": {n: quantize_rtn(w, bits, group).dequantize() for n, w in mats.items()},
            "gptq": {n: quantize_gptq(w, c, bits, group).dequantize() for n, w in mats.items()},
            "svd": truncated_svd(mats, rank).reconstruct(),
            "wsvd": whitened_svd(mats, c, rank).reconstruct(),
        }
        for method in METHODS:
            out[method][name] = output_error(mats, approx[method], score[name])
    return out


def run(moments_path: Path, score_path: Path | None = None) -> dict:
    from expert_weight_error import download, load_layers

    moments = torch.load(moments_path)
    scored = torch.load(score_path) if score_path else None
    layers = load_layers(download())
    points = byte_points()
    result = {"moments": moments["report"], "byte_points": points, "layers": {}}
    if scored:
        result["scored_on"] = scored["report"]
    for i, (kind, ws) in layers.items():
        m = {"gate_up": moments["gate_up"][i], "down": moments["down"][i]}
        s = {"gate_up": scored["gate_up"][i], "down": scored["down"][i]} if scored else None
        result["layers"][str(i)] = {
            "kind": kind,
            **{str(p["bits"]): block_errors(ws, m, p["bits"], p["matched_rank"], score=s) for p in points},
        }
        print(f"layer {i} done", flush=True)
    return result


def format_table(result: dict) -> str:
    fitted, layers = result["moments"], result["layers"]
    report = result.get("scored_on", fitted)
    lines = [
        f"Relative output error ||(W - W_hat) X|| / ||W X|| on {report['frames']} frames "
        f"({report['rows_per_layer']:,} input rows per layer, captured on {report['device']}).",
        f"Scored on {report.get('index', 'calibration_libero_spatial.json')}; gptq and wsvd fitted on "
        f"{fitted.get('index', 'calibration_libero_spatial.json')}"
        + (" (held out)." if "scored_on" in result else " (the same frames: in-sample)."),
        "Mean over the 32 expert layers (min to max in brackets). Columns pair by stored bytes.",
        "",
    ]
    for name in ("gate_up", "down"):
        lines.append(f"{name}:   bits / rank   " + "   ".join(f"{m:>20}" for m in METHODS))
        for p in result["byte_points"]:
            cells = []
            for m in METHODS:
                xs = [lay[str(p["bits"])][m][name] for lay in layers.values()]
                cells.append(f"{sum(xs) / len(xs):.3f} [{min(xs):.3f}, {max(xs):.3f}]")
            lines.append(
                f"          {p['bits']:>4} / {p['matched_rank']:<4}   "
                + "   ".join(f"{c:>20}" for c in cells)
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--moments", type=Path, required=True, help="gptq and wsvd are fitted on these")
    parser.add_argument("--score", type=Path, help="score on this capture instead (needs --tag)")
    parser.add_argument("--tag", help="suffix of the output files when --score is given")
    args = parser.parse_args()
    if (args.score is None) != (args.tag is None):
        parser.error("--score and --tag go together")
    result = run(args.moments, args.score)
    stem = "expert_output_error" + (f"_{args.tag}" if args.tag else "")
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(result, indent=1) + "\n")
    (OUT_DIR / f"{stem}.txt").write_text(format_table(result))
    print(format_table(result))
