"""Objectives over simulated request timelines, and the Pareto front."""

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

# (metric, higher is better). A candidate is on the front if no other one is at
# least as good on every axis and better on one.
PARETO_AXES = (
    ("goodput_per_gpu", True),
    ("p90_ttft_s", False),
    ("p90_tpot_s", False),
)


# Whether a higher value is better, for every metric a simulation records.
HIGHER_IS_BETTER = {
    "goodput_per_gpu": True,
    "slo_attainment": True,
    "output_tokens_per_s_per_gpu": True,
    "prefix_cache_hit": True,
    "p50_ttft_s": False,
    "p90_ttft_s": False,
    "p50_tpot_s": False,
    "p90_tpot_s": False,
    "mean_session_s": False,
    "duration_s": False,
    "decode_kv_idle_token_s": False,
}


@dataclass(frozen=True)
class SLO:
    ttft_s: float
    tpot_s: float

    def __post_init__(self):
        for name in ("ttft_s", "tpot_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"slo.{name} must be finite and positive")

    def met_by(self, timeline: dict) -> bool:
        tpot = timeline["tpot_s"]
        return timeline["ttft_s"] <= self.ttft_s and (
            tpot is None or tpot <= self.tpot_s
        )


def percentile(values: Iterable[float], q: float) -> Optional[float]:
    """Linear interpolation between order statistics, as numpy's default."""
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(timelines: Sequence[dict], slo: SLO, gpus: int) -> dict:
    """Metrics of one run.

    Each timeline has ``session_id``, ``arrival_s``, ``finish_s``, ``ttft_s``,
    ``tpot_s`` (None for a single output token) and ``output_tokens``.
    """
    if not timelines:
        raise ValueError("No request timelines to summarize")
    start = min(t["arrival_s"] for t in timelines)
    duration = max(t["finish_s"] for t in timelines) - start
    if duration <= 0:
        raise ValueError("The run has no duration")
    good = sum(slo.met_by(t) for t in timelines)
    sessions: dict[str, list[dict]] = {}
    for timeline in timelines:
        sessions.setdefault(timeline["session_id"], []).append(timeline)
    session_s = [
        max(t["finish_s"] for t in turns) - min(t["arrival_s"] for t in turns)
        for turns in sessions.values()
    ]
    tpots = [t["tpot_s"] for t in timelines if t["tpot_s"] is not None]
    return {
        "requests": len(timelines),
        "gpus": gpus,
        "duration_s": duration,
        "slo_attainment": good / len(timelines),
        "goodput_per_gpu": good / duration / gpus,
        "output_tokens_per_s_per_gpu": (
            sum(t["output_tokens"] for t in timelines) / duration / gpus
        ),
        "p50_ttft_s": percentile([t["ttft_s"] for t in timelines], 50),
        "p90_ttft_s": percentile([t["ttft_s"] for t in timelines], 90),
        "p50_tpot_s": percentile(tpots, 50),
        "p90_tpot_s": percentile(tpots, 90),
        "mean_session_s": sum(session_s) / len(session_s),
    }


def pareto_front(metrics: Sequence[dict], axes=PARETO_AXES) -> list[int]:
    """Indices of the non-dominated entries; a missing value is the worst one."""

    def score(entry: dict) -> tuple[float, ...]:
        return tuple(
            -math.inf if entry[name] is None else entry[name] if up else -entry[name]
            for name, up in axes
        )

    scores = [score(entry) for entry in metrics]

    def dominates(a, b) -> bool:
        return a != b and all(x >= y for x, y in zip(a, b))

    return [
        index
        for index, own in enumerate(scores)
        if not any(dominates(other, own) for other in scores)
    ]


def rank(metrics: Sequence[dict]) -> list[int]:
    """Indices by goodput per GPU, then by the remaining Pareto axes."""
    return sorted(
        range(len(metrics)),
        key=lambda i: (
            -metrics[i]["goodput_per_gpu"],
            metrics[i]["p90_ttft_s"],
            math.inf if metrics[i]["p90_tpot_s"] is None else metrics[i]["p90_tpot_s"],
        ),
    )
