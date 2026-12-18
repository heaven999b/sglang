"""Multi-turn agent sessions and their closed-loop replay.

A turn arrives one tool call after the previous turn finished, so arrivals depend
on the serving configuration under test. The OFFLINE simulator replays fixed
timestamps; ``replay_to_fixed_point`` reruns it with arrivals recomputed from the
last run's completions until they stop moving.
"""

import json
import math
import random
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Optional, Sequence

# Synthetic token ids stay below every current model's vocabulary size.
_TOKEN_IDS = (1_000, 30_000)
# Arrivals move on this grid, so that rounding noise cannot keep a replay moving.
_ARRIVAL_DECIMALS = 6


@dataclass(frozen=True)
class Turn:
    prompt_tokens: int  # New tokens: the user message or tool result.
    output_tokens: int
    tool_s: float = 0.0  # From this turn's completion to the next turn's arrival.


@dataclass(frozen=True)
class Session:
    session_id: str
    arrival_s: float
    turns: tuple[Turn, ...]
    project: int = 0  # Sessions of one project share a prompt prefix.
    shared_prefix_tokens: int = 0

    def __post_init__(self):
        if not self.turns:
            raise ValueError(f"Session {self.session_id!r} has no turns")
        if not math.isfinite(self.arrival_s) or self.arrival_s < 0:
            raise ValueError(f"Session {self.session_id!r} has an invalid arrival")
        if self.shared_prefix_tokens < 0:
            raise ValueError(f"Session {self.session_id!r} has a negative prefix")
        for turn in self.turns:
            if turn.prompt_tokens < 1 or turn.output_tokens < 1:
                raise ValueError(f"Session {self.session_id!r} has an empty turn")
            if not math.isfinite(turn.tool_s) or turn.tool_s < 0:
                raise ValueError(f"Session {self.session_id!r} has an invalid tool_s")


@dataclass(frozen=True)
class SyntheticWorkload:
    """Lognormal turn lengths and tool latencies; medians and log-space sigmas."""

    sessions: int
    arrival_rate: float  # Sessions per second.
    seed: int = 0
    projects: int = 2
    shared_prefix_tokens: int = 2048
    min_turns: int = 2
    max_turns: int = 6
    prompt_tokens_median: float = 400.0
    prompt_tokens_sigma: float = 0.8
    output_tokens_median: float = 100.0
    output_tokens_sigma: float = 0.6
    tool_s_median: float = 2.0
    tool_s_sigma: float = 1.0
    max_context_tokens: int = 16_384  # A session ends before it would exceed this.

    def __post_init__(self):
        if min(self.sessions, self.projects, self.min_turns) < 1:
            raise ValueError("sessions, projects and min_turns must be >= 1")
        if self.max_turns < self.min_turns:
            raise ValueError("max_turns must be >= min_turns")
        if not math.isfinite(self.arrival_rate) or self.arrival_rate <= 0:
            raise ValueError("arrival_rate must be finite and positive")
        if not 0 <= self.shared_prefix_tokens < self.max_context_tokens:
            raise ValueError("shared_prefix_tokens must be below max_context_tokens")
        for name in ("prompt_tokens", "output_tokens", "tool_s"):
            median = getattr(self, f"{name}_median")
            sigma = getattr(self, f"{name}_sigma")
            if not (math.isfinite(median) and median > 0):
                raise ValueError(f"{name}_median must be finite and positive")
            if not (math.isfinite(sigma) and sigma >= 0):
                raise ValueError(f"{name}_sigma must be finite and non-negative")

    def generate(self) -> list[Session]:
        rng = random.Random(f"sessions-{self.seed}")

        def draw(name: str) -> float:
            return rng.lognormvariate(
                math.log(getattr(self, f"{name}_median")),
                getattr(self, f"{name}_sigma"),
            )

        sessions, arrival = [], 0.0
        for index in range(self.sessions):
            turns, context = [], self.shared_prefix_tokens
            for _ in range(rng.randint(self.min_turns, self.max_turns)):
                turn = Turn(
                    prompt_tokens=max(1, round(draw("prompt_tokens"))),
                    output_tokens=max(1, round(draw("output_tokens"))),
                    tool_s=round(draw("tool_s"), 3),
                )
                context += turn.prompt_tokens + turn.output_tokens
                if context > self.max_context_tokens:
                    break
                turns.append(turn)
            project = rng.randrange(self.projects)
            if turns:
                sessions.append(
                    Session(
                        session_id=f"s{index}",
                        arrival_s=round(arrival, _ARRIVAL_DECIMALS),
                        turns=tuple(turns),
                        project=project,
                        shared_prefix_tokens=self.shared_prefix_tokens,
                    )
                )
            arrival += rng.expovariate(self.arrival_rate)
        if not sessions:
            raise ValueError("Every session exceeded max_context_tokens")
        return sessions


def load_sessions(path: Path) -> list[Session]:
    """Read one session per JSONL line: lengths and timings only, no text."""
    sessions = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            row["turns"] = tuple(Turn(**turn) for turn in row["turns"])
            sessions.append(Session(**row))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{number}: invalid session: {error}") from error
    if not sessions:
        raise ValueError(f"{path} has no sessions")
    if len({session.session_id for session in sessions}) != len(sessions):
        raise ValueError(f"{path} repeats a session_id")
    return sessions


def build_sessions(config: dict, base_dir: Path) -> list[Session]:
    """Sessions from ``{"trace": path}`` or from SyntheticWorkload fields."""
    if "trace" in config:
        if len(config) > 1:
            raise ValueError("workload.trace cannot be combined with other fields")
        return load_sessions(base_dir / config["trace"])
    unknown = set(config) - {field.name for field in fields(SyntheticWorkload)}
    if unknown:
        raise ValueError(f"Unknown workload fields: {sorted(unknown)}")
    return SyntheticWorkload(**config).generate()


@dataclass(frozen=True)
class Request:
    rid: str
    session_id: str
    turn: int
    token_ids: list[int]
    output_tokens: int


class ClosedLoopReplay:
    """The requests of every session and the arrivals their completions imply."""

    def __init__(self, sessions: Sequence[Session], seed: int = 0):
        self.sessions = list(sessions)
        self.requests: list[Request] = []
        prefixes: dict[int, list[int]] = {}

        def tokens(name: str, count: int) -> list[int]:
            rng = random.Random(f"{name}-{seed}")
            return [rng.randrange(*_TOKEN_IDS) for _ in range(count)]

        for session in self.sessions:
            length = session.shared_prefix_tokens
            prefix = prefixes.get(session.project, [])
            if len(prefix) < length:
                prefix = tokens(f"project-{session.project}", length)
                prefixes[session.project] = prefix
            history = prefix[:length]
            for index, turn in enumerate(session.turns):
                rid = self.rid(session, index)
                history = history + tokens(f"{rid}-prompt", turn.prompt_tokens)
                self.requests.append(
                    Request(rid, session.session_id, index, history, turn.output_tokens)
                )
                history = history + tokens(f"{rid}-output", turn.output_tokens)

    @staticmethod
    def rid(session: Session, turn: int) -> str:
        return f"{session.session_id}/t{turn}"

    def max_tokens(self) -> int:
        """The longest prompt plus output, which one decode instance must hold."""
        return max(len(r.token_ids) + r.output_tokens for r in self.requests)

    def arrivals(self, finish_s: Optional[dict[str, float]] = None) -> dict[str, float]:
        """Arrivals given each request's completion, or as if serving took no time."""
        arrivals = {}
        for session in self.sessions:
            arrival = session.arrival_s
            for index, turn in enumerate(session.turns):
                rid = self.rid(session, index)
                arrivals[rid] = round(arrival, _ARRIVAL_DECIMALS)
                done = arrival if finish_s is None else finish_s[rid]
                arrival = done + turn.tool_s
        return arrivals


@dataclass(frozen=True)
class Run:
    """One simulation: each request's completion, and the caller's result."""

    finish_s: dict[str, float]
    # Completion times the router reads as instance load on the next run.
    end_times: dict[str, dict[str, float]]
    result: object


@dataclass(frozen=True)
class FixedPoint:
    result: object
    rounds: int
    residual_s: float  # Largest change of an input that another run would see.
    converged: bool


def replay_to_fixed_point(
    simulate: Callable[[dict[str, float], dict], Run],
    replay: ClosedLoopReplay,
    *,
    max_rounds: int = 100,
    tolerance_s: float = 1e-5,
) -> FixedPoint:
    """Rerun ``simulate(arrivals, end_times)`` until its inputs reproduce themselves.

    A completion depends only on earlier arrivals, so every round makes a longer
    prefix of the timeline exact, and a deterministic simulator converges.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    arrivals, end_times = replay.arrivals(), {}
    for round_number in range(1, max_rounds + 1):
        run = simulate(arrivals, end_times)
        next_arrivals = replay.arrivals(run.finish_s)
        residual = max(abs(next_arrivals[rid] - arrivals[rid]) for rid in arrivals)
        for rid, ends in run.end_times.items():
            for role, end in ends.items():
                used = end_times.get(rid, {}).get(role, math.inf)
                residual = max(residual, abs(end - used))
        if residual <= tolerance_s:
            return FixedPoint(run.result, round_number, residual, True)
        arrivals, end_times = next_arrivals, run.end_times
    return FixedPoint(run.result, max_rounds, residual, False)
