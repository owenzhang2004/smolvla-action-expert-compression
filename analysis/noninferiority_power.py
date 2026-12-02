"""Paired non-inferiority power and Wilson half-widths at a given number of paired episodes.

Normal approximation used in course-design.md §5.1 (label: Estimate). The paired difference
(compressed - FP16 success, in points) has SE = 100 * sqrt(d / n), where d is the fraction of
discordant pairs. A point is non-inferior when the lower bound of a one-sided 95% interval is
above -margin, i.e. when the observed difference exceeds -margin + z_0.95 * SE.

    python analysis/noninferiority_power.py
"""

from math import sqrt
from statistics import NormalDist

Z95_ONE_SIDED = NormalDist().inv_cdf(0.95)
MARGIN = 5.0  # points (course-design.md §5.1)


def paired_se(n: int, discordance: float) -> float:
    return 100 * sqrt(discordance / n)


def pass_bar(n: int, discordance: float, margin: float = MARGIN) -> float:
    """Smallest observed difference (points) that passes non-inferiority."""
    return -margin + Z95_ONE_SIDED * paired_se(n, discordance)


def power(n: int, discordance: float, true_diff: float, margin: float = MARGIN) -> float:
    se = paired_se(n, discordance)
    return 1 - NormalDist().cdf((pass_bar(n, discordance, margin) - true_diff) / se)


def wilson_half_width(p: float, n: int, z: float = 1.96) -> float:
    """Half-width of a 95% Wilson interval, in points."""
    return 100 * z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def main() -> None:
    print("n    disc  SE    pass_if_obs>  power(d=0)  power(d=-2)  wilson_half(p=0.9)")
    for n in (150, 250, 300, 500):
        for d in (0.20, 0.35):
            print(
                f"{n:<4d} {d:.2f}  {paired_se(n, d):4.2f}  {pass_bar(n, d):+6.2f}"
                f"        {power(n, d, 0):.2f}        {power(n, d, -2):.2f}"
                f"         {wilson_half_width(0.9, n):.1f}"
            )


if __name__ == "__main__":
    main()
