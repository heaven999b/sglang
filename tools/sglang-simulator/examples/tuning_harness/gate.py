"""Promote a candidate only if paired real-hardware runs beat the noise.

Run baseline (A) and candidate (B) back to back, alternating the order: AB, BA,
AB, ... Drift within a pair then cancels over the two orders. The harness does
not launch real servers; it judges the measurements it is given.
"""

import itertools
import math
import random
from dataclasses import asdict, dataclass
from typing import Optional, Sequence

_EXACT_PAIRS = 16
_SAMPLED_FLIPS = 100_000


@dataclass(frozen=True)
class Pair:
    order: str
    baseline: float
    candidate: float

    def __post_init__(self):
        if self.order not in ("AB", "BA"):
            raise ValueError(f"order must be 'AB' or 'BA', got {self.order!r}")
        for name in ("baseline", "candidate"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")


@dataclass(frozen=True)
class Verdict:
    decision: str  # "promote", "reject" or "inconclusive".
    reason: str
    pairs: int
    gain: float  # Geometric mean improvement; 0.05 is 5% better.
    p_value: Optional[float]
    order_effect: Optional[float]  # Mean log gain in AB pairs minus BA pairs.

    def as_dict(self) -> dict:
        return asdict(self)


def sign_flip_p_value(values: Sequence[float]) -> float:
    """One-sided exact test that ``values`` are not symmetric around zero."""
    observed = math.fsum(values)
    slack = 1e-12 * math.fsum(abs(value) for value in values)
    if len(values) <= _EXACT_PAIRS:
        flips = itertools.product((1, -1), repeat=len(values))
        total, extra = 2 ** len(values), 0
    else:
        rng = random.Random(0)
        flips = ([rng.choice((1, -1)) for _ in values] for _ in range(_SAMPLED_FLIPS))
        # Count the observed assignment too, so that a sample cannot report 0.
        total, extra = _SAMPLED_FLIPS + 1, 1
    reached = sum(
        math.fsum(sign * value for sign, value in zip(signs, values))
        >= observed - slack
        for signs in flips
    )
    return (reached + extra) / total


def judge(
    pairs: Sequence[Pair],
    *,
    higher_is_better: bool,
    min_gain: float = 0.0,
    alpha: float = 0.05,
) -> Verdict:
    """Test whether the candidate improves on the baseline by more than min_gain."""
    if not pairs:
        raise ValueError("The gate needs at least one pair")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not math.isfinite(min_gain) or min_gain < 0:
        raise ValueError("min_gain must be finite and non-negative")
    sign = 1 if higher_is_better else -1
    gains = [sign * math.log(pair.candidate / pair.baseline) for pair in pairs]
    by_order = {
        order: [gain for gain, pair in zip(gains, pairs) if pair.order == order]
        for order in ("AB", "BA")
    }
    gain = math.expm1(math.fsum(gains) / len(gains))
    order_effect = None
    if all(by_order.values()):
        ab, ba = (math.fsum(values) / len(values) for values in by_order.values())
        order_effect = ab - ba

    def verdict(decision: str, reason: str, p_value: Optional[float] = None):
        return Verdict(decision, reason, len(pairs), gain, p_value, order_effect)

    if abs(len(by_order["AB"]) - len(by_order["BA"])) > 1:
        return verdict("inconclusive", "AB and BA pairs are not balanced")
    if 0.5 ** len(pairs) > alpha:
        needed = math.ceil(math.log(alpha, 0.5))
        return verdict("inconclusive", f"alpha={alpha} needs at least {needed} pairs")
    threshold = math.log1p(min_gain)
    p_value = sign_flip_p_value([value - threshold for value in gains])
    if p_value <= alpha:
        return verdict("promote", f"gain exceeds {min_gain:.1%}", p_value)
    return verdict("reject", f"gain above {min_gain:.1%} is not established", p_value)


def compare_with_simulation(
    pairs: Sequence[Pair], simulated_baseline: float, simulated_candidate: float
) -> dict:
    """Relative errors of the simulated values and of the simulated change.

    The change is None if the simulated baseline is 0.
    """

    def mean(name: str) -> float:
        return math.fsum(getattr(pair, name) for pair in pairs) / len(pairs)

    real = math.exp(
        math.fsum(math.log(p.candidate / p.baseline) for p in pairs) / len(pairs)
    )
    simulated = simulated_candidate / simulated_baseline if simulated_baseline else None
    return {
        "baseline_error": simulated_baseline / mean("baseline") - 1,
        "candidate_error": simulated_candidate / mean("candidate") - 1,
        "simulated_change": None if simulated is None else simulated - 1,
        "measured_change": real - 1,
        "same_direction": (
            None if simulated is None else (simulated - 1) * (real - 1) > 0
        ),
    }
