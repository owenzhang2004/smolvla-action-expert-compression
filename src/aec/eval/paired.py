"""Paired comparison of an arm against the reference on the same episodes (course-design.md 5.1).

An episode is (task, initial state); both arms ran it with the same noise. The difference in success
rate is estimated on the episodes both arms finished, with a bootstrap that resamples episodes within
each task (so the conclusion is conditional on the tasks run).

  non-inferior  the one-sided 95% lower bound of (arm - reference) is above -5 points
  futile        the one-sided 95% upper bound is below -5 points (section 6.2: skip stage 2)
"""

import random

MARGIN = -0.05
RESAMPLES = 10_000


def pair(reference: list[dict], arm: list[dict]) -> dict[int, list[tuple[bool, bool]]]:
    """{task: [(reference success, arm success), ...]} over the episodes both files contain."""

    def outcomes(records: list[dict]) -> dict[tuple[int, int], bool]:
        return {(r["task"], r["init_state"]): bool(r["success"]) for r in records if not r.get("warmup")}

    ref, other = outcomes(reference), outcomes(arm)
    pairs: dict[int, list[tuple[bool, bool]]] = {}
    for key in sorted(ref.keys() & other.keys()):
        pairs.setdefault(key[0], []).append((ref[key], other[key]))
    return pairs


def difference(pairs: dict[int, list[tuple[bool, bool]]]) -> float:
    """Arm success rate minus reference success rate, over all pairs."""
    flat = [p for task in pairs.values() for p in task]
    return sum(int(a) - int(r) for r, a in flat) / len(flat)


def compare(pairs: dict[int, list[tuple[bool, bool]]], resamples: int = RESAMPLES, seed: int = 0) -> dict:
    """The paired estimate with one-sided 95% bootstrap bounds, stratified by task."""
    flat = [p for task in pairs.values() for p in task]
    n = len(flat)
    if n == 0:
        raise ValueError("no episode was run by both arms")
    rng = random.Random(f"aec-bootstrap:{seed}")
    deltas = {t: [int(a) - int(r) for r, a in ps] for t, ps in pairs.items()}
    draws = sorted(sum(sum(rng.choices(d, k=len(d))) for d in deltas.values()) / n for _ in range(resamples))
    lower, upper = draws[int(0.05 * resamples)], draws[int(0.95 * resamples) - 1]
    return {
        "pairs": n,
        "tasks": sorted(pairs),
        "reference_success": sum(r for r, _ in flat) / n,
        "arm_success": sum(a for _, a in flat) / n,
        "difference": difference(pairs),
        "lower95_one_sided": lower,
        "upper95_one_sided": upper,
        "discordant": sum(r != a for r, a in flat) / n,
        "reference_only": sum(r and not a for r, a in flat),  # episodes only the reference solved
        "arm_only": sum(a and not r for r, a in flat),
        "non_inferior": lower > MARGIN,
        "futile": upper < MARGIN,
    }


def repeatability(pairs: dict[int, list[tuple[bool, bool]]]) -> dict:
    """Two runs of ONE arm on the same episodes: how many episodes changed outcome ("flips").

    With the same weights, initial state and noise, a flip comes only from run-to-run numerical
    differences. The flip rate is the floor under any arm-against-reference discordance.
    """
    flat = [p for task in pairs.values() for p in task]
    if not flat:
        raise ValueError("no episode was run by both runs")
    lost, gained = sum(a and not b for a, b in flat), sum(b and not a for a, b in flat)
    return {
        "pairs": len(flat),
        "flips": lost + gained,
        "flip_rate": (lost + gained) / len(flat),
        "success_to_failure": lost,
        "failure_to_success": gained,
        "first_success": sum(a for a, _ in flat) / len(flat),
        "second_success": sum(b for _, b in flat) / len(flat),
        "flips_per_task": {t: sum(a != b for a, b in ps) for t, ps in sorted(pairs.items())},
    }
