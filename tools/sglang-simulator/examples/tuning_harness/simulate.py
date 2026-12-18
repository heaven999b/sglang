"""Run one candidate through the OFFLINE PD benchmark, in its own process.

The simulator installs process-wide hooks and reads its config once, and SGLang
kills its whole process tree when a scheduler fails, so candidates never share a
process with the harness or with each other.
"""

import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from .space import Candidate
from .workload import ClosedLoopReplay, Run, Session, Turn, replay_to_fixed_point

PACKAGE_PARENT = Path(__file__).resolve().parents[1]
SGLANG_ROOT = Path(__file__).resolve().parents[4]
_BOOTSTRAP_PORT = 18_998
# The candidate or the PD benchmark owns these.
_RESERVED_ARGS = (
    "model_path",
    "chunked_prefill_size",
    "disaggregation_mode",
    "disaggregation_transfer_backend",
    "disaggregation_bootstrap_port",
    "disaggregation_decode_allocation_policy",
)


class SimulationFailed(RuntimeError):
    pass


def check_inputs(sim_config: dict, *server_args: dict) -> None:
    """Reject settings under which candidates could not be compared."""
    if (sim_config.get("scheduler") or {}).get("ignore_cpu_overhead") is not True:
        raise ValueError(
            "Set scheduler.ignore_cpu_overhead in the simulator config: the "
            "closed-loop replay needs runs that repeat exactly"
        )
    if not sim_config.get("kv_transfer_config"):
        raise ValueError(
            "Set kv_transfer_config in the simulator config: without it KV "
            "transfers are free and allocation policies cannot be compared"
        )
    if sim_config.get("output_length"):
        raise ValueError(
            "Remove output_length from the simulator config: the workload sets the "
            "length of every turn"
        )
    for args in server_args:
        reserved = sorted(set(args) & set(_RESERVED_ARGS))
        if reserved:
            raise ValueError(f"The harness sets these server args itself: {reserved}")


def _bootstrap_room(rid: str) -> int:
    return int.from_bytes(hashlib.sha256(rid.encode()).digest()[:7], "big")


def _run_worker(job: dict) -> dict:
    """Simulate ``job`` in this process; called only by the worker command."""
    os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = job["sim_config"]
    os.environ["SGLANG_SIMULATOR_OUTPUT_MODE"] = "OFFLINE"
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner, PDRouter
    from sglang.srt.server_args import ServerArgs

    candidate = Candidate(**job["candidate"])
    sessions = [
        Session(**{**row, "turns": tuple(Turn(**turn) for turn in row["turns"])})
        for row in job["sessions"]
    ]
    replay = ClosedLoopReplay(sessions, job["seed"])

    def server_args(role: str, index: int) -> ServerArgs:
        return ServerArgs(
            **{
                "load_format": "dummy",
                "skip_tokenizer_init": True,
                **job["server_args"],
                **job[f"{role}_server_args"],
                "model_path": job["model_path"],
                "chunked_prefill_size": candidate.chunked_prefill_size,
                "disaggregation_mode": role,
                "disaggregation_transfer_backend": "mooncake",
                "disaggregation_bootstrap_port": _BOOTSTRAP_PORT + index,
                "disaggregation_decode_allocation_policy": (
                    candidate.decode_allocation_policy
                ),
            }
        )

    num_prefill, num_decode = candidate.instances
    router = PDRouter(candidate.router, candidate.router, end_times={})
    with tempfile.TemporaryDirectory(prefix="tuning-harness-") as output_dir:
        runner = PDDisaggBenchmarkRunner(
            [server_args("prefill", index) for index in range(num_prefill)],
            [server_args("decode", index) for index in range(num_decode)],
            output_dir=output_dir,
            router=router,
            model_decode_reservation=True,
        )

        def simulate(arrivals: dict, end_times: dict) -> Run:
            runner.flush_cache()
            router.end_times = end_times
            # Power-of-two routing samples from the global generator.
            random.seed(job["seed"])
            dataset = SimpleDataset(
                reqs=[
                    GenericRequest(
                        token_ids=request.token_ids,
                        input_length=len(request.token_ids),
                        output_length=request.output_tokens,
                        custom_params={"created_time": arrivals[request.rid]},
                        extra_args={
                            "rid": request.rid,
                            # The room picks a transfer queue; the runner would
                            # draw a new one for every run.
                            "bootstrap_room": _bootstrap_room(request.rid),
                        },
                    )
                    for request in sorted(
                        replay.requests, key=lambda r: (arrivals[r.rid], r.rid)
                    )
                ]
            )
            metrics = runner.benchmark(BenchmarkConfig(), dataset)
            stats = {stat["rid"]: stat for stat in runner.get_request_stats()}
            if len(stats) != len(replay.requests):
                raise SimulationFailed(
                    f"{len(replay.requests) - len(stats)} requests did not finish"
                )
            decode = {stat["rid"]: stat for stat in runner.get_decode_request_stats()}
            prefill = {stat["rid"]: stat for stat in runner.get_prefill_request_stats()}
            return Run(
                finish_s={rid: stat["last_event_time"] for rid, stat in stats.items()},
                end_times={
                    rid: {
                        "prefill": prefill[rid]["last_event_time"],
                        "decode": max(
                            decode[rid]["last_event_time"], decode[rid]["queue_end"]
                        ),
                    }
                    for rid in stats
                },
                result=(metrics, stats),
            )

        try:
            outcome = replay_to_fixed_point(
                simulate, replay, max_rounds=job["max_rounds"]
            )
        finally:
            runner.shutdown()

    metrics, stats = outcome.result
    timelines = []
    for request in replay.requests:
        stat = stats[request.rid]
        latencies = stat["gen_token_latencies"]
        rest = latencies[1:]
        timelines.append(
            {
                "rid": request.rid,
                "session_id": request.session_id,
                "turn": request.turn,
                "arrival_s": stat["created_time"],
                "finish_s": stat["last_event_time"],
                "ttft_s": latencies[0],
                "tpot_s": sum(rest) / len(rest) if rest else None,
                "output_tokens": request.output_tokens,
            }
        )
    return {
        "replay": {
            "rounds": outcome.rounds,
            "converged": outcome.converged,
            "residual_s": (
                outcome.residual_s if math.isfinite(outcome.residual_s) else None
            ),
        },
        "timelines": timelines,
        "prefix_cache_hit": float(metrics["prefix_cache_reused_ratio"]),
        "decode_kv_idle_token_s": float(metrics["decode_kv_idle_token_s"]),
    }


def worker_main(job_path: str, result_path: str) -> None:
    result = _run_worker(json.loads(Path(job_path).read_text()))
    Path(result_path).write_text(json.dumps(result, allow_nan=False))


def simulate(job: dict, log_path: Path, timeout_s: float) -> dict:
    """Run ``job`` in a worker process and return its result."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Run this checkout, whose version the ledger records, not an installed SGLang.
    paths = [
        str(SGLANG_ROOT / "python"),
        str(SGLANG_ROOT / "tools" / "sglang-simulator" / "src"),
        str(SGLANG_ROOT),
        str(PACKAGE_PARENT),
        os.environ.get("PYTHONPATH"),
    ]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in paths if path)}
    with tempfile.TemporaryDirectory(prefix="tuning-harness-job-") as tmp:
        job_path, result_path = Path(tmp, "job.json"), Path(tmp, "result.json")
        job_path.write_text(json.dumps(job, allow_nan=False))
        with log_path.open("w") as log:
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    __package__,
                    "worker",
                    str(job_path),
                    str(result_path),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=SGLANG_ROOT,
                start_new_session=True,
            )
            try:
                worker.wait(timeout_s)
            except subprocess.TimeoutExpired as error:
                raise SimulationFailed(
                    f"timed out after {timeout_s:g} s; see {log_path}"
                ) from error
            finally:
                # Schedulers are the worker's children; leave none behind.
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                worker.wait()
        if worker.returncode != 0 or not result_path.exists():
            raise SimulationFailed(
                f"worker exited with {worker.returncode}; see {log_path}"
            )
        return json.loads(result_path.read_text())
