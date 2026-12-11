"""Paired statistics for the eval harness (DESIGN.md (h), grundregeln 1 and 2; J-9).

Pure functions on 0/1 results per item, standard library only. The exact tests and the one-sided bounds are
those of the router (``gateway.stages.route.stats``); this module adds what the harness needs around them:

* ``pair`` builds the 2x2 table of two arms over the items both have a valid result for;
* ``mcnemar`` is the exact two-sided McNemar test, ``exact_binomial_p`` the exact binomial test (also one-sided);
* ``non_inferior`` and ``superior`` decide the release criteria of T4 and the redirect rule of T5;
* ``noise_floor`` quantifies how far two runs of the *same* arm differ (temperature 0 is not reproducible);
  ``beyond_noise`` says whether an effect between two arms is larger than that floor;
* ``wilson`` is a Wilson interval for a single accuracy.

Only items with a valid result in both arms are paired. Aborts, runaways, injection errors and transport errors never
enter a pair (they are counted elsewhere), so they can never turn into a wrong answer here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from gateway.stages.route.stats import (
    NonInferiority,
    binom_tail_ge,
    binom_tail_le,
    fisher_exact_p,
    mcnemar_exact_p,
    non_inferiority,
    poisson_lower,
    poisson_upper,
)

__all__ = [
    "NonInferiority",
    "Pair",
    "NoiseFloor",
    "pair",
    "mcnemar",
    "exact_binomial_p",
    "non_inferior",
    "superior",
    "noise_floor",
    "beyond_noise",
    "wilson",
    "fisher_exact_p",
]

#: Margin of non-inferiority for redirects away from GPU-B, in percentage points (J-9). One-sided 95 %.
DEFAULT_MARGIN_PP = 1.0
DEFAULT_ALPHA = 0.05


@dataclass(frozen=True)
class Pair:
    """2x2 table of two arms over the items valid in both. ``first`` is the reference, ``second`` the candidate."""

    n: int
    both: int
    neither: int
    only_first: int
    only_second: int

    @property
    def discordant(self) -> int:
        return self.only_first + self.only_second

    @property
    def difference_pp(self) -> float:
        """``second - first`` in percentage points over the paired items (0 for an empty pair)."""
        return 100.0 * (self.only_second - self.only_first) / self.n if self.n else 0.0

    @property
    def accuracy_first(self) -> float:
        return (self.both + self.only_first) / self.n if self.n else math.nan

    @property
    def accuracy_second(self) -> float:
        return (self.both + self.only_second) / self.n if self.n else math.nan


def pair(first: Mapping[str, int | bool], second: Mapping[str, int | bool]) -> Pair:
    """Pair two ``item id -> 0/1`` mappings over the items present in both (absent items are not wrong, just unpaired)."""
    keys = sorted(first.keys() & second.keys())
    both = neither = only_first = only_second = 0
    for key in keys:
        a, b = bool(first[key]), bool(second[key])
        if a and b:
            both += 1
        elif a:
            only_first += 1
        elif b:
            only_second += 1
        else:
            neither += 1
    return Pair(len(keys), both, neither, only_first, only_second)


def mcnemar(p: Pair) -> float:
    """Exact two-sided McNemar p-value (exact binomial test on the discordant pairs)."""
    return mcnemar_exact_p(p.only_first, p.only_second)


def exact_binomial_p(successes: int, trials: int, p0: float = 0.5, *, alternative: str = "two-sided") -> float:
    """Exact binomial test. ``alternative``: ``two-sided`` (sum of all outcomes not more likely than the observed one),
    ``greater`` or ``less``."""
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("successes must lie between 0 and trials")
    if not 0.0 <= p0 <= 1.0:
        raise ValueError("p0 must be a probability")
    if alternative == "greater":
        return binom_tail_ge(successes, trials, p0)
    if alternative == "less":
        return binom_tail_le(successes, trials, p0)
    if alternative != "two-sided":
        raise ValueError("alternative must be two-sided, greater or less")

    def pmf(k: int) -> float:
        return math.comb(trials, k) * (p0**k) * ((1.0 - p0) ** (trials - k))

    observed = pmf(successes)
    return min(1.0, sum(q for q in (pmf(k) for k in range(trials + 1)) if q <= observed * (1 + 1e-9)))


def non_inferior(
    p: Pair, *, margin_pp: float = DEFAULT_MARGIN_PP, alpha: float = DEFAULT_ALPHA
) -> NonInferiority:
    """Is the candidate (``second``) not worse than the reference (``first``) by more than ``margin_pp``?

    Delegates to the router's two-bound rule (conditional and conservative bound, the stricter one counts), so a
    sample with few discordant pairs cannot prove non-inferiority from nothing.
    """
    if p.n <= 0:
        raise ValueError("no paired items")
    return non_inferiority(p.only_second, p.only_first, p.n, margin_pp=margin_pp, alpha=alpha)


def superior(p: Pair, *, alpha: float = DEFAULT_ALPHA) -> bool:
    """One-sided exact McNemar: the candidate is better than the reference at level ``alpha``."""
    if p.only_second <= p.only_first:
        return False
    return binom_tail_ge(p.only_second, p.discordant, 0.5) < alpha


# --------------------------------------------------------------------------- noise floor


@dataclass(frozen=True)
class NoiseFloor:
    """How much two runs of the same arm differ by chance (reference against reference)."""

    n: int
    discordant: int
    #: observed net difference of the two runs in percentage points (second minus first)
    difference_pp: float
    #: share of items on which the two runs disagree, in percentage points (the instability of the arm)
    instability_pp: float
    #: two-sided 95 % upper limit of the absolute net difference, in percentage points
    upper_pp: float
    p_two_sided: float


def noise_floor(run1: Mapping[str, int | bool], run2: Mapping[str, int | bool], *, alpha: float = DEFAULT_ALPHA) -> NoiseFloor:
    """Floor from two runs of the same arm. The upper limit is the Bonferroni combination of the two exact Poisson
    bounds of the discordant counts (``alpha / 2`` each side), conservative on purpose: a small sample gets a wide floor."""
    p = pair(run1, run2)
    if p.n == 0:
        raise ValueError("the two runs share no item")
    larger, smaller = max(p.only_first, p.only_second), min(p.only_first, p.only_second)
    upper = max(0.0, poisson_upper(larger, alpha / 2) - poisson_lower(smaller, alpha / 2))
    return NoiseFloor(
        n=p.n,
        discordant=p.discordant,
        difference_pp=p.difference_pp,
        instability_pp=100.0 * p.discordant / p.n,
        upper_pp=100.0 * upper / p.n,
        p_two_sided=mcnemar(p),
    )


def beyond_noise(effect: Pair, floor: NoiseFloor, *, alpha: float = DEFAULT_ALPHA) -> bool:
    """An effect between two arms counts only if it is significant **and** larger than the noise floor."""
    return effect.n > 0 and mcnemar(effect) < alpha and abs(effect.difference_pp) > floor.upper_pp


# --------------------------------------------------------------------------- single accuracy


def wilson(successes: int, trials: int, *, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval (two-sided 95 % by default) for a proportion."""
    if trials <= 0:
        return (math.nan, math.nan)
    phat = successes / trials
    denom = 1 + z * z / trials
    centre = (phat + z * z / (2 * trials)) / denom
    half = z * math.sqrt(phat * (1 - phat) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
