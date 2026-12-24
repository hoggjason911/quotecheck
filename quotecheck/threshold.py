"""Where to draw the line, with a promise attached.

The model gives a score, not an answer. Accept everything above some line, and some false claims
will slip through. An auditor would ask: at this line, how bad could the slip rate be, given that
I only checked a sample? This file finds the lowest line where, with 95% confidence, no more than
`limit` of false claims get accepted.

How it works. Take n false claims the model has never seen. Suppose k of them score above the line.
If the true slip rate were as bad as `limit`, how likely would we be to see k or fewer? If that
chance is under 5%, a rate that bad is ruled out. That is the same reasoning as attribute sampling
in an audit. Lines are tried from the strictest down, stopping at the first one that fails, so
trying many lines doesn't use up the 5% (Angelopoulos et al., "Learn then Test", 2021).

The promise holds only for claims like the ones in the sample. New kinds of claims break it, and
the README shows by how much.
"""
from math import exp, lgamma, log


def chance_of_so_few(k: int, n: int, rate: float) -> float:
    """P(k or fewer slips out of n) if the true slip rate were `rate`."""
    if rate <= 0:
        return 1.0
    total = 0.0
    for i in range(k + 1):
        total += exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(rate) + (n - i) * log(1 - rate))
    return min(total, 1.0)


def highest_plausible_rate(k: int, n: int, doubt: float = 0.05) -> float:
    """The upper end of what the slip rate could be: the rate at which k or fewer has a 5% chance."""
    low, high = k / n, 1.0
    if k == n:
        return 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if chance_of_so_few(k, n, middle) > doubt else (low, middle)
    return high


def find_line(false_scores: list[float], limit: float, doubt: float = 0.05) -> float | None:
    """The lowest score to accept at, or None if this sample can't support the promise at any line."""
    ranked, n, line = sorted(false_scores, reverse=True), len(false_scores), None
    # Accepting "above ranked[k]" lets exactly the k higher-scoring false claims through.
    for k in range(n):
        if chance_of_so_few(k, n, limit) > doubt:
            break
        line = ranked[k]
    return line


def interval(right: int, n: int, doubt: float = 0.05) -> tuple[float, float]:
    """An exact 95% range for an accuracy measured on n cases (Clopper-Pearson)."""
    return 1 - highest_plausible_rate(n - right, n, doubt / 2), highest_plausible_rate(right, n, doubt / 2)
