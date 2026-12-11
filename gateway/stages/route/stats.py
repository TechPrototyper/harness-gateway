"""Exact small-sample statistics for the router tables and the offline replay (DESIGN.md (e), J-9).

Pure functions on counts, standard library only. Three things are needed:

* the exact two-sided McNemar test (exact binomial test on the discordant pairs) and Fisher's
  exact test for unpaired counts, to check the p-values that the dominance table states;
* a one-sided lower confidence bound for the paired difference ``candidate - incumbent`` in
  percentage points, which decides whether a redirect away from GPU-B is *proven*.

Two bounds are computed and both have to clear the margin (``non_inferior``):

``lower_conditional``
    The design's method: exact binomial on the discordant pairs, one-sided 95 %. It conditions on
    the number of discordant pairs, so with very few of them it would "prove" non-inferiority
    from nothing (zero discordant pairs give a lower bound of exactly 0).
``lower_conservative``
    Bonferroni over two exact one-sided Poisson bounds (``alpha / 2`` each) for the two kinds of
    discordant pairs. It does not condition, so a lack of discordant pairs on a small sample is
    not evidence: zero of both on 35 items gives a bound of about -10 points.

``redirected`` is the number of items the router would send to the candidate. Items that stay
with the incumbent are identical by construction and contribute nothing; ``n`` is the total.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _log_binom_pmf(k: int, m: int, theta: float) -> float:
    if theta <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if theta >= 1.0:
        return 0.0 if k == m else -math.inf
    return (
        math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
        + k * math.log(theta) + (m - k) * math.log1p(-theta)
    )


def binom_tail_ge(k: int, m: int, theta: float) -> float:
    """``P(X >= k)`` for ``X ~ Bin(m, theta)``."""
    if k <= 0:
        return 1.0
    if k > m:
        return 0.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, m, theta)) for i in range(k, m + 1)))


def binom_tail_le(k: int, m: int, theta: float) -> float:
    """``P(X <= k)`` for ``X ~ Bin(m, theta)``."""
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, m, theta)) for i in range(0, k + 1)))


def mcnemar_exact_p(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value (binomial test, ``theta = 0.5``, on the discordant pairs)."""
    if only_first < 0 or only_second < 0:
        raise ValueError("counts must not be negative")
    m = only_first + only_second
    if m == 0:
        return 1.0
    return min(1.0, 2.0 * binom_tail_le(min(only_first, only_second), m, 0.5))


def fisher_exact_p(a_positive: int, a_total: int, b_positive: int, b_total: int) -> float:
    """Fisher's exact test, two-sided (all tables not more probable than the observed one)."""
    if not (0 <= a_positive <= a_total and 0 <= b_positive <= b_total):
        raise ValueError("positives must lie between 0 and the group size")
    total = a_total + b_total
    positives = a_positive + b_positive

    def prob(k: int) -> float:
        return math.comb(positives, k) * math.comb(total - positives, a_total - k) / math.comb(total, a_total)

    low = max(0, a_total - (total - positives))
    high = min(a_total, positives)
    observed = prob(a_positive)
    return min(1.0, sum(p for p in (prob(k) for k in range(low, high + 1)) if p <= observed * (1 + 1e-9)))


# --------------------------------------------------------------------------- one-sided bounds


def _bisect(fn, lo: float, hi: float, *, increasing: bool, target: float) -> float:
    """Root of ``fn(x) = target`` on ``[lo, hi]`` for a monotone ``fn``."""
    for _ in range(200):
        mid = (lo + hi) / 2
        value = fn(mid)
        if (value < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _poisson_cdf(k: int, mu: float) -> float:
    if mu <= 0:
        return 1.0
    return min(1.0, sum(math.exp(-mu + i * math.log(mu) - math.lgamma(i + 1)) for i in range(0, k + 1)))


def poisson_lower(count: int, alpha: float) -> float:
    """Exact one-sided lower ``1 - alpha`` bound for a Poisson mean given ``count`` events."""
    if count <= 0:
        return 0.0
    # P(X >= count | mu) = alpha, increasing in mu
    return _bisect(
        lambda mu: 1.0 - _poisson_cdf(count - 1, mu), 0.0, float(count) * 4 + 50, increasing=True, target=alpha
    )


def poisson_upper(count: int, alpha: float) -> float:
    """Exact one-sided upper ``1 - alpha`` bound for a Poisson mean given ``count`` events."""
    if count < 0:
        raise ValueError("count must not be negative")
    # P(X <= count | mu) = alpha, decreasing in mu
    return _bisect(lambda mu: _poisson_cdf(count, mu), 0.0, float(count) * 4 + 50, increasing=False, target=alpha)


def binomial_lower(successes: int, trials: int, alpha: float) -> float:
    """Clopper-Pearson one-sided lower ``1 - alpha`` bound for a binomial proportion."""
    if successes <= 0:
        return 0.0
    return _bisect(
        lambda theta: binom_tail_ge(successes, trials, theta), 0.0, 1.0, increasing=True, target=alpha
    )


@dataclass(frozen=True)
class NonInferiority:
    """Paired comparison candidate against incumbent, in percentage points."""

    n: int
    #: items on which only the candidate / only the incumbent is right (among the redirected items)
    only_candidate: int
    only_incumbent: int
    difference_pp: float
    lower_conditional_pp: float
    lower_conservative_pp: float
    margin_pp: float
    alpha: float
    p_two_sided: float

    @property
    def lower_pp(self) -> float:
        """The stricter of the two bounds."""
        return min(self.lower_conditional_pp, self.lower_conservative_pp)

    @property
    def non_inferior(self) -> bool:
        return self.lower_pp > -self.margin_pp


def non_inferiority(
    only_candidate: int,
    only_incumbent: int,
    n: int,
    *,
    margin_pp: float = 1.0,
    alpha: float = 0.05,
    redirected: int | None = None,
) -> NonInferiority:
    """One-sided ``1 - alpha`` lower bound of ``(only_candidate - only_incumbent) / n``.

    ``redirected``: how many items go to the candidate at all (default: all ``n``). With nothing
    redirected the two systems are identical and the bound is exactly zero.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if only_candidate < 0 or only_incumbent < 0:
        raise ValueError("counts must not be negative")
    discordant = only_candidate + only_incumbent
    moved = n if redirected is None else redirected
    if discordant > moved or moved > n:
        raise ValueError("discordant pairs cannot exceed the redirected items, which cannot exceed n")
    difference = 100.0 * (only_candidate - only_incumbent) / n
    if moved == 0:
        return NonInferiority(n, 0, 0, 0.0, 0.0, 0.0, margin_pp, alpha, 1.0)
    if discordant == 0:
        conditional = 0.0
    else:
        theta_low = binomial_lower(only_candidate, discordant, alpha)
        conditional = 100.0 * (2.0 * theta_low - 1.0) * discordant / n
    conservative = 100.0 * (poisson_lower(only_candidate, alpha / 2) - poisson_upper(only_incumbent, alpha / 2)) / n
    return NonInferiority(
        n=n,
        only_candidate=only_candidate,
        only_incumbent=only_incumbent,
        difference_pp=difference,
        lower_conditional_pp=conditional,
        lower_conservative_pp=conservative,
        margin_pp=margin_pp,
        alpha=alpha,
        p_two_sided=mcnemar_exact_p(only_candidate, only_incumbent),
    )
