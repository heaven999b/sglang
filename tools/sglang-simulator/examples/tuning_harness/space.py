"""Candidate PD configurations and how to enumerate them."""

import itertools
import random
import re
from dataclasses import asdict, dataclass, fields

_POLICIES = ("early", "prefill_start", "prefill_complete")
_ROUTERS = ("round_robin", "power_of_two")


@dataclass(frozen=True)
class Candidate:
    decode_allocation_policy: str = "early"
    chunked_prefill_size: int = 8192
    pd_ratio: str = "1P1D"
    router: str = "round_robin"

    def __post_init__(self):
        if self.decode_allocation_policy not in _POLICIES:
            raise ValueError(
                f"decode_allocation_policy must be one of {_POLICIES}, "
                f"got {self.decode_allocation_policy!r}"
            )
        if self.router not in _ROUTERS:
            raise ValueError(f"router must be one of {_ROUTERS}, got {self.router!r}")
        size = self.chunked_prefill_size
        if type(size) is not int or size < 1:
            raise ValueError("chunked_prefill_size must be a positive integer")
        if not re.fullmatch(r"[1-9]\d*P[1-9]\d*D", str(self.pd_ratio)):
            raise ValueError(f"pd_ratio must look like '1P2D', got {self.pd_ratio!r}")

    @property
    def instances(self) -> tuple[int, int]:
        prefill, decode = self.pd_ratio[:-1].split("P")
        return int(prefill), int(decode)

    @property
    def label(self) -> str:
        return (
            f"{self.pd_ratio} {self.decode_allocation_policy} "
            f"chunk={self.chunked_prefill_size} {self.router}"
        )

    def as_dict(self) -> dict:
        return asdict(self)


def grid(space: dict) -> list[Candidate]:
    """Every combination of ``{field: [values]}``; other fields keep defaults."""
    unknown = set(space) - {field.name for field in fields(Candidate)}
    if unknown:
        raise ValueError(f"Unknown search space fields: {sorted(unknown)}")
    for name, values in space.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"space.{name} must be a non-empty list")
    combinations = itertools.product(*space.values())
    candidates = [Candidate(**dict(zip(space, values))) for values in combinations]
    return list(dict.fromkeys(candidates))


def choose(space: dict, search: dict) -> list[Candidate]:
    """Candidates for ``{"method": "grid"}`` or ``{"method": "random", ...}``."""
    candidates = grid(space)
    options = dict(search)
    method = options.pop("method", "grid")
    if method == "random":
        samples, seed = options.pop("samples"), options.pop("seed", 0)
        if type(samples) is not int or samples < 1:
            raise ValueError("search.samples must be a positive integer")
        candidates = random.Random(seed).sample(
            candidates, min(samples, len(candidates))
        )
    elif method != "grid":
        raise ValueError(f"search.method must be 'grid' or 'random', got {method!r}")
    if options:
        raise ValueError(f"Unknown search fields: {sorted(options)}")
    return candidates
