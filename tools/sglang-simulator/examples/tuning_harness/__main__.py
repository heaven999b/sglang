"""Command line: ``search`` candidates in HiSim, then ``gate`` one on hardware."""

import argparse
import json
import signal
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .gate import Pair, compare_with_simulation, judge
from .ledger import Ledger, file_hash, simulator_files, source_version, stable_hash
from .report import HIGHER_IS_BETTER, SLO, pareto_front, rank, summarize
from .simulate import (
    SGLANG_ROOT,
    SimulationFailed,
    check_inputs,
    simulate,
    worker_main,
)
from .space import Candidate, choose
from .workload import ClosedLoopReplay, build_sessions

_REQUIRED = ("model_path", "sim_config", "workload", "space", "slo")
_OPTIONAL = {
    "server_args": dict,
    "prefill_server_args": dict,
    "decode_server_args": dict,
    "search": dict,
    "seed": int,
    "max_rounds": lambda: 100,
    "timeout_s": lambda: 1800,
}


def _load(path: Path, required, optional) -> dict:
    config = json.loads(path.read_text())
    missing = [name for name in required if name not in config]
    unknown = sorted(set(config) - set(required) - set(optional))
    if missing or unknown:
        raise ValueError(f"{path}: missing fields {missing}, unknown fields {unknown}")
    return config


def load_config(path: Path) -> dict:
    config = _load(path, _REQUIRED, _OPTIONAL)
    return {**{name: make() for name, make in _OPTIONAL.items()}, **config}


def load_measurements(path: Path) -> dict:
    data = _load(
        path,
        ("metric", "higher_is_better", "baseline", "candidate", "pairs"),
        ("min_gain", "alpha"),
    )
    higher, metric = data["higher_is_better"], data["metric"]
    if metric not in HIGHER_IS_BETTER:
        raise ValueError(f"{path}: metric must be one of {sorted(HIGHER_IS_BETTER)}")
    if type(higher) is not bool:
        raise ValueError(f"{path}: higher_is_better must be true or false")
    if HIGHER_IS_BETTER[metric] is not higher:
        raise ValueError(f"{path}: higher_is_better is wrong for {metric}")
    return data


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _table(records: list[dict], order: list[int], front: set[int]) -> str:
    header = (
        "| # | candidate | goodput / GPU (req/s) | SLO met | p90 TTFT (s) "
        "| p90 TPOT (ms) | prefix hit | idle decode KV (token-s) | Pareto |"
    )
    lines = [header, "|---:|---|---:|---:|---:|---:|---:|---:|:---:|"]
    for place, index in enumerate(order, 1):
        record = records[index]
        m = record["metrics"]
        tpot = "-" if m["p90_tpot_s"] is None else f"{m['p90_tpot_s'] * 1e3:.1f}"
        lines.append(
            f"| {place} | {Candidate(**record['candidate']).label} "
            f"| {m['goodput_per_gpu']:.4f} | {m['slo_attainment']:.1%} "
            f"| {m['p90_ttft_s']:.3f} | {tpot} | {m['prefix_cache_hit']:.1%} "
            f"| {m['decode_kv_idle_token_s']:.0f} "
            f"| {'yes' if index in front else ''} |"
        )
    return "\n".join(lines)


def search(config_path: Path, out_dir: Path, run=simulate) -> int:
    config = load_config(config_path)
    base_dir = config_path.resolve().parent
    sim_config_path = (base_dir / config["sim_config"]).resolve()
    sim_config = json.loads(sim_config_path.read_text())
    role_args = [
        config[name]
        for name in ("server_args", "prefill_server_args", "decode_server_args")
    ]
    check_inputs(sim_config, *role_args)
    slo = SLO(**config["slo"])
    candidates = choose(config["space"], config["search"])
    sessions = build_sessions(config["workload"], base_dir)
    replay = ClosedLoopReplay(sessions, config["seed"])

    # A relative path in the config is relative to it; otherwise it is a model id.
    local_model = (base_dir / config["model_path"]).resolve()
    model_path = str(local_model) if local_model.is_dir() else config["model_path"]
    model_config = local_model / "config.json"
    job = {
        "model_path": model_path,
        "sim_config": str(sim_config_path),
        "server_args": config["server_args"],
        "prefill_server_args": config["prefill_server_args"],
        "decode_server_args": config["decode_server_args"],
        "sessions": [asdict(session) for session in sessions],
        "seed": config["seed"],
        "max_rounds": config["max_rounds"],
    }
    inputs = {
        "workload_sha256": stable_hash(job["sessions"]),
        "sim_config_sha256": stable_hash(sim_config),
        "sim_files_sha256": simulator_files(sim_config, sim_config_path, SGLANG_ROOT),
        "model": config["model_path"],
        "model_config_sha256": (
            file_hash(model_config) if model_config.is_file() else None
        ),
        "server_args": role_args,
        "slo": asdict(slo),
        "seed": config["seed"],
        "max_rounds": config["max_rounds"],
    }
    version = source_version(SGLANG_ROOT)
    ledger = Ledger(out_dir / "ledger.jsonl")
    print(
        f"{len(candidates)} candidates, {len(sessions)} sessions, "
        f"{len(replay.requests)} requests, longest context {replay.max_tokens()} tokens"
    )

    records = []
    for number, candidate in enumerate(candidates, 1):
        key = stable_hash([candidate.as_dict(), inputs, version])
        # Without a commit nothing identifies the code that produced a record.
        record = ledger.finished(key) if version["commit"] else None
        reused = record is not None
        if not reused:
            record = {
                "kind": "simulation",
                "key": key,
                "created_at": _now(),
                "candidate": candidate.as_dict(),
                "inputs": inputs,
                "sglang": version,
            }
            log_path = out_dir / "logs" / f"{key[:12]}.log"
            try:
                result = run(
                    {**job, "candidate": candidate.as_dict()},
                    log_path,
                    config["timeout_s"],
                )
                prefill, decode = candidate.instances
                gpus = sum(
                    count * _gpus(config["server_args"], role)
                    for count, role in (
                        (prefill, config["prefill_server_args"]),
                        (decode, config["decode_server_args"]),
                    )
                )
                record.update(
                    status="ok" if result["replay"]["converged"] else "unconverged",
                    replay=result["replay"],
                    metrics={
                        **summarize(result["timelines"], slo, gpus),
                        "prefix_cache_hit": result["prefix_cache_hit"],
                        "decode_kv_idle_token_s": result["decode_kv_idle_token_s"],
                    },
                )
            except SimulationFailed as error:
                record.update(status="failed", error=str(error))
            record = ledger.append(record)
        records.append(record)
        note = record.get("error") or f"{record['replay']['rounds']} rounds"
        print(
            f"[{number}/{len(candidates)}] {candidate.label}: {record['status']} "
            f"({note}{', reused' if reused else ''})",
            flush=True,
        )

    ranked = [record for record in records if record["status"] == "ok"]
    metrics = [record["metrics"] for record in ranked]
    order, front = rank(metrics), pareto_front(metrics)
    skipped = [record for record in records if record["status"] != "ok"]
    report = _table(ranked, order, set(front)) if ranked else "No candidate finished."
    if skipped:
        report += "\n\nNot ranked:\n" + "\n".join(
            f"- {Candidate(**record['candidate']).label}: "
            + (record.get("error") or "the closed-loop replay did not converge")
            for record in skipped
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report + "\n")
    print(f"\n{report}")
    return 1 if skipped else 0


def _gpus(common: dict, role: dict) -> int:
    args = {**common, **role}
    return args.get("tp_size", 1) * args.get("pp_size", 1) * args.get("dp_size", 1)


def _simulated_arms(
    records: list[dict], arms: dict[str, Candidate], metric: str
) -> tuple[float, float] | None:
    """Both arms' latest simulated values from one set of inputs and one version."""
    runs: dict[str, dict[str, float]] = {}
    for record in reversed(records):
        if record["kind"] != "simulation" or record["status"] != "ok":
            continue
        run = runs.setdefault(stable_hash([record["inputs"], record["sglang"]]), {})
        for name, arm in arms.items():
            value = record["metrics"].get(metric)
            if record["candidate"] == arm.as_dict() and value is not None:
                run.setdefault(name, value)
        if len(run) == len(arms):
            return run["baseline"], run["candidate"]
    return None


def gate(measurements_path: Path, ledger_path: Path | None) -> int:
    data = load_measurements(measurements_path)
    pairs = [Pair(**pair) for pair in data["pairs"]]
    verdict = judge(
        pairs,
        higher_is_better=data["higher_is_better"],
        min_gain=data.get("min_gain", 0.0),
        alpha=data.get("alpha", 0.05),
    )
    arms = {name: Candidate(**data[name]) for name in ("baseline", "candidate")}
    if arms["baseline"] == arms["candidate"]:
        raise ValueError(f"{measurements_path}: baseline and candidate are the same")
    record = {
        "kind": "gate",
        "created_at": _now(),
        "metric": data["metric"],
        "baseline": arms["baseline"].as_dict(),
        "candidate": arms["candidate"].as_dict(),
        "measurements_sha256": file_hash(measurements_path),
        "verdict": verdict.as_dict(),
        "simulation": None,
    }
    if ledger_path is not None:
        ledger = Ledger(ledger_path)
        simulated = _simulated_arms(ledger.records(), arms, data["metric"])
        if simulated is not None:
            record["simulation"] = compare_with_simulation(pairs, *simulated)
        ledger.append(record)
    print(json.dumps(record, indent=2))
    return 0 if verdict.decision == "promote" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tuning_harness", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("search", help="simulate and rank candidates")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("gate", help="judge paired hardware measurements")
    command.add_argument("--measurements", type=Path, required=True)
    command.add_argument(
        "--ledger", type=Path, help="compare with these simulations and record here"
    )
    command = commands.add_parser("worker")
    command.add_argument("job")
    command.add_argument("result")
    args = parser.parse_args(argv)
    if args.command == "worker":
        worker_main(args.job, args.result)
        return 0
    if args.command == "search":
        # Unwind on SIGTERM too, so that the running worker is cleaned up.
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
        return search(args.config, args.out)
    return gate(args.measurements, args.ledger)


if __name__ == "__main__":
    sys.exit(main())
