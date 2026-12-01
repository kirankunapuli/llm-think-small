"""Intervals and paired-delta statistics, stdlib only.

Every headline number this project reports is a rate over a few hundred items, so the
interval is part of the claim. Two rules the helpers here enforce:

* Rates come with Wilson intervals, not the normal approximation. At 0.9 over 200 items the
  normal interval runs past 1.0, and at 0.98 over 200 it is a third of the true width.
* Two arms are compared with a paired bootstrap over per-item differences. The arms see the
  same items, so the paired interval is much tighter than the difference of two independent
  intervals, and it answers the question actually being asked: on the items we have, how
  often does the tuned model win that the base model does not?
"""

from __future__ import annotations

import math
import random

__all__ = ["wilson", "rate", "paired_bootstrap", "exact_mcnemar"]


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate."""
    if total <= 0:
        raise ValueError("wilson() needs at least one trial")
    successes = max(0, min(successes, total))
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - spread), min(1.0, centre + spread)


def rate(successes: int, total: int) -> dict:
    """Point estimate plus interval, in the shape the result files use."""
    lo, hi = wilson(successes, total)
    return {
        "n": total,
        "correct": successes,
        "accuracy": successes / total if total else 0.0,
        "ci_low": lo,
        "ci_high": hi,
    }


def paired_bootstrap(
    base: list[bool],
    tuned: list[bool],
    iterations: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap the mean per-item difference tuned - base.

    Items must be aligned: `base[i]` and `tuned[i]` are the same question. Resampling items
    (not arms) is what makes the interval narrow enough to distinguish a small real gain
    from noise; resampling the two arms independently would need several times as many
    items to say the same thing.
    """
    if len(base) != len(tuned):
        raise ValueError(f"arms are not paired: {len(base)} base vs {len(tuned)} tuned items")
    n = len(base)
    if n == 0:
        raise ValueError("paired_bootstrap() needs at least one item")

    deltas = [int(bool(t)) - int(bool(b)) for b, t in zip(base, tuned, strict=True)]
    observed = sum(deltas) / n

    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        total = 0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()

    lo = samples[int((alpha / 2) * iterations)]
    hi = samples[min(iterations - 1, int((1 - alpha / 2) * iterations))]
    return {
        "n": n,
        "base_rate": sum(int(bool(b)) for b in base) / n,
        "tuned_rate": sum(int(bool(t)) for t in tuned) / n,
        "delta": observed,
        "ci_low": lo,
        "ci_high": hi,
        "tuned_wins": sum(1 for d in deltas if d > 0),
        "base_wins": sum(1 for d in deltas if d < 0),
        "ties": sum(1 for d in deltas if d == 0),
        "iterations": iterations,
    }


def exact_mcnemar(base: list[bool], tuned: list[bool]) -> float:
    """Two-sided exact McNemar p-value over discordant pairs.

    Reported next to the bootstrap because the bootstrap interval answers "how big" and
    this answers "could this be chance". Both use the same discordant pairs, so when one
    says the effect is small and the other says it is unlikely, that is the honest read.
    """
    base_wins = sum(1 for b, t in zip(base, tuned, strict=True) if bool(b) and not bool(t))
    tuned_wins = sum(1 for b, t in zip(base, tuned, strict=True) if bool(t) and not bool(b))
    n = base_wins + tuned_wins
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(base_wins, tuned_wins) + 1)) / 2**n
    return min(1.0, 2 * tail)
