"""Tuning harness contracts that need no simulator; E2E runs a real search."""

import itertools
import json
import math
import random
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from tuning_harness import __main__ as cli  # noqa: E402
from tuning_harness.gate import (  # noqa: E402
    Pair,
    compare_with_simulation,
    judge,
    sign_flip_p_value,
)
from tuning_harness.ledger import (  # noqa: E402
    Ledger,
    simulator_files,
    source_version,
    stable_hash,
)
from tuning_harness.report import (  # noqa: E402
    HIGHER_IS_BETTER,
    SLO,
    pareto_front,
    percentile,
    rank,
    summarize,
)
from tuning_harness.simulate import (  # noqa: E402
    SimulationFailed,
    check_inputs,
    simulate,
)
from tuning_harness.space import Candidate, choose, grid  # noqa: E402
from tuning_harness.workload import (  # noqa: E402
    ClosedLoopReplay,
    Run,
    Session,
    SyntheticWorkload,
    Turn,
    build_sessions,
    load_sessions,
    replay_to_fixed_point,
)

CONFIG = EXAMPLES / "tuning_harness" / "configs" / "agent_pd.json"


def _workload(**fields):
    return SyntheticWorkload(**{"sessions": 20, "arrival_rate": 2.0, **fields})


def test_synthetic_sessions_are_reproducible_and_bounded():
    sessions = _workload(seed=3).generate()
    assert sessions == _workload(seed=3).generate()
    assert sessions != _workload(seed=4).generate()
    assert sessions[0].arrival_s == 0
    arrivals = [session.arrival_s for session in sessions]
    assert arrivals == sorted(arrivals)

    limit = 4096
    tight = _workload(max_context_tokens=limit, shared_prefix_tokens=2048).generate()
    assert ClosedLoopReplay(tight).max_tokens() <= limit
    assert all(session.turns for session in tight)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"sessions": 0}, "must be >= 1"),
        ({"min_turns": 4, "max_turns": 2}, "max_turns"),
        ({"arrival_rate": 0}, "arrival_rate"),
        ({"shared_prefix_tokens": 20_000}, "max_context_tokens"),
        ({"tool_s_median": float("nan")}, "tool_s_median"),
        ({"prompt_tokens_sigma": -1}, "prompt_tokens_sigma"),
    ],
)
def test_invalid_workloads_are_rejected(fields, message):
    with pytest.raises(ValueError, match=message):
        _workload(**fields)


def test_traces_load_lengths_and_reject_bad_rows(tmp_path):
    path = tmp_path / "sessions.jsonl"
    row = {
        "session_id": "a",
        "arrival_s": 0.5,
        "turns": [
            {"prompt_tokens": 10, "output_tokens": 2, "tool_s": 1.5},
            {"prompt_tokens": 5, "output_tokens": 1},
        ],
    }
    path.write_text(json.dumps(row) + "\n\n")
    assert build_sessions({"trace": path.name}, tmp_path) == [
        Session("a", 0.5, (Turn(10, 2, 1.5), Turn(5, 1)))
    ]
    with pytest.raises(ValueError, match="cannot be combined"):
        build_sessions({"trace": path.name, "seed": 1}, tmp_path)
    with pytest.raises(ValueError, match="Unknown workload fields"):
        build_sessions({"sessions": 1, "arrival_rate": 1, "typo": 1}, tmp_path)
    path.write_text(json.dumps(row) + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="repeats a session_id"):
        load_sessions(path)
    path.write_text(json.dumps({**row, "turns": [{"prompt_tokens": 0}]}))
    with pytest.raises(ValueError, match="sessions.jsonl:1"):
        load_sessions(path)


def test_prompts_grow_by_the_history_and_share_project_prefixes():
    turns = (Turn(30, 7, 1.0), Turn(20, 5))
    replay = ClosedLoopReplay(
        [
            Session("a", 0.0, turns, project=0, shared_prefix_tokens=100),
            Session("b", 1.0, turns, project=0, shared_prefix_tokens=60),
            Session("c", 2.0, turns, project=1, shared_prefix_tokens=100),
        ]
    )
    prompts = {request.rid: request.token_ids for request in replay.requests}
    assert [len(prompts[f"a/t{i}"]) for i in range(2)] == [130, 130 + 7 + 20]
    assert prompts["a/t1"][:130] == prompts["a/t0"]
    assert prompts["a/t0"][:60] == prompts["b/t0"][:60]
    assert prompts["a/t0"][:100] != prompts["c/t0"][:100]
    assert prompts["a/t0"][100:] != prompts["b/t0"][60:]
    assert replay.max_tokens() == 130 + 7 + 20 + 5


def _fifo_server(replay, rate=100.0):
    """A one-slot server: completions depend only on earlier arrivals."""
    length = {r.rid: len(r.token_ids) + 4 * r.output_tokens for r in replay.requests}

    def simulate(arrivals, end_times):
        clock, finish = 0.0, {}
        for rid in sorted(arrivals, key=lambda r: (arrivals[r], r)):
            clock = max(clock, arrivals[rid]) + length[rid] / rate
            finish[rid] = clock
        return Run(finish, {rid: {"decode": t} for rid, t in finish.items()}, finish)

    return simulate


def _closed_loop(replay, rate=100.0):
    """The same server driven turn by turn, without iterating."""
    length = {r.rid: len(r.token_ids) + 4 * r.output_tokens for r in replay.requests}
    ready = [(s.arrival_s, replay.rid(s, 0), s, 0) for s in replay.sessions]
    clock, finish = 0.0, {}
    while ready:
        ready.sort(key=lambda item: (round(item[0], 6), item[1]))
        arrival, rid, session, turn = ready.pop(0)
        clock = max(clock, round(arrival, 6)) + length[rid] / rate
        finish[rid] = clock
        if turn + 1 < len(session.turns):
            ready.append(
                (
                    clock + session.turns[turn].tool_s,
                    replay.rid(session, turn + 1),
                    session,
                    turn + 1,
                )
            )
    return finish


@pytest.mark.parametrize("seed", range(5))
def test_the_fixed_point_is_the_closed_loop(seed):
    replay = ClosedLoopReplay(
        _workload(seed=seed, sessions=8, shared_prefix_tokens=64).generate()
    )
    point = replay_to_fixed_point(_fifo_server(replay), replay)
    assert point.converged and point.residual_s <= 1e-5
    expected = _closed_loop(replay)
    assert point.result == pytest.approx(expected, abs=1e-4)
    # A zero-gap or fixed-timestamp replay would not match it.
    first = _fifo_server(replay)(replay.arrivals(), {}).result
    assert max(abs(first[rid] - expected[rid]) for rid in expected) > 0.1


def test_replay_reports_when_it_does_not_settle():
    replay = ClosedLoopReplay([Session("a", 0.0, (Turn(1, 1, 1.0), Turn(1, 1)))])
    calls = itertools.count(1)

    def drifting(arrivals, end_times):
        finish = {rid: at + next(calls) for rid, at in arrivals.items()}
        return Run(finish, {}, "last")

    point = replay_to_fixed_point(drifting, replay, max_rounds=4)
    assert (point.rounds, point.converged, point.result) == (4, False, "last")
    assert point.residual_s > 0


def test_replay_waits_for_router_loads_to_settle():
    replay = ClosedLoopReplay([Session("a", 0.0, (Turn(1, 1),))])
    seen = []

    def simulate(arrivals, end_times):
        seen.append(end_times)
        return Run({"a/t0": 1.0}, {"a/t0": {"decode": 1.0}}, None)

    assert replay_to_fixed_point(simulate, replay).rounds == 2
    assert seen == [{}, {"a/t0": {"decode": 1.0}}]


def test_candidates_parse_and_enumerate():
    candidate = Candidate(pd_ratio="2P10D")
    assert candidate.instances == (2, 10)
    space = {"chunked_prefill_size": [512, 1024, 512], "pd_ratio": ["1P1D", "1P2D"]}
    candidates = grid(space)
    assert len(candidates) == 4
    assert {c.decode_allocation_policy for c in candidates} == {"early"}
    assert choose(space, {}) == candidates
    sampled = choose(space, {"method": "random", "samples": 3, "seed": 1})
    assert len(set(sampled)) == 3 and set(sampled) <= set(candidates)
    assert sampled == choose(space, {"method": "random", "samples": 3, "seed": 1})
    assert len(choose(space, {"method": "random", "samples": 99})) == 4


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Candidate(decode_allocation_policy="late"), "decode_allocation"),
        (lambda: Candidate(pd_ratio="0P1D"), "pd_ratio"),
        (lambda: Candidate(router="sticky"), "router"),
        (lambda: Candidate(chunked_prefill_size=0), "chunked_prefill_size"),
        (lambda: Candidate(chunked_prefill_size=True), "chunked_prefill_size"),
        (lambda: grid({"chunk": [1]}), "Unknown search space"),
        (lambda: grid({"pd_ratio": []}), "non-empty list"),
        (lambda: choose({}, {"method": "bayes"}), "search.method"),
        (lambda: choose({}, {"method": "grid", "samples": 3}), "Unknown search"),
        (lambda: choose({}, {"method": "random", "samples": 0}), "samples"),
    ],
)
def test_invalid_spaces_are_rejected(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def _timeline(session, arrival, finish, ttft, tpot, tokens=10):
    return {
        "session_id": session,
        "arrival_s": arrival,
        "finish_s": finish,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "output_tokens": tokens,
    }


def test_summary_counts_goodput_per_gpu():
    timelines = [
        _timeline("a", 1.0, 2.0, 0.5, 0.05),
        _timeline("a", 3.0, 6.0, 2.0, 0.05),  # Misses TTFT.
        _timeline("b", 2.0, 11.0, 1.0, 0.2),  # Misses TPOT.
        _timeline("b", 4.0, 5.0, 1.0, None, tokens=1),  # One token has no TPOT.
    ]
    summary = summarize(timelines, SLO(ttft_s=1.0, tpot_s=0.1), gpus=4)
    assert summary["duration_s"] == 10.0
    assert summary["slo_attainment"] == 0.5
    assert summary["goodput_per_gpu"] == pytest.approx(2 / 10 / 4)
    assert summary["output_tokens_per_s_per_gpu"] == pytest.approx(31 / 10 / 4)
    assert summary["mean_session_s"] == pytest.approx((5 + 9) / 2)
    assert summary["p50_ttft_s"] == 1.0
    with pytest.raises(ValueError, match="No request timelines"):
        summarize([], SLO(1, 1), gpus=1)


def test_percentiles_match_numpy():
    numpy = pytest.importorskip("numpy")
    rng = random.Random(0)
    for size in (1, 2, 7, 50):
        values = [rng.random() for _ in range(size)]
        for q in (0, 37.5, 50, 90, 99, 100):
            assert percentile(values, q) == pytest.approx(numpy.percentile(values, q))
    assert percentile([], 50) is None


def test_pareto_front_and_ranking():
    def entry(goodput, ttft, tpot):
        return {"goodput_per_gpu": goodput, "p90_ttft_s": ttft, "p90_tpot_s": tpot}

    metrics = [
        entry(1.0, 1.0, 0.01),
        entry(2.0, 2.0, 0.01),  # Faster overall, slower first token.
        entry(1.0, 1.5, 0.01),  # Dominated by the first.
        entry(2.0, 2.0, 0.01),  # A tie does not dominate.
        entry(2.0, 2.0, None),  # Unknown TPOT is the worst one.
    ]
    assert pareto_front(metrics) == [0, 1, 3]
    assert rank(metrics) == [1, 3, 4, 0, 2]


def _pairs(gains, baseline=10.0):
    return [
        Pair("AB" if index % 2 == 0 else "BA", baseline, baseline * (1 + gain))
        for index, gain in enumerate(gains)
    ]


def test_the_gate_needs_gains_beyond_the_noise():
    def decide(gains, **options):
        return judge(_pairs(gains), higher_is_better=True, **options)

    steady = decide([0.05, 0.06, 0.04, 0.05, 0.06, 0.05])
    assert (steady.decision, steady.p_value) == ("promote", 1 / 64)
    assert steady.gain == pytest.approx(0.05, abs=0.005)
    assert decide([0.05, 0.06, 0.04, 0.05, 0.06, 0.05], min_gain=0.05).decision == (
        "reject"
    )
    assert decide([0.2, -0.15, 0.18, -0.1, 0.05, -0.08]).decision == "reject"
    assert decide([-0.05] * 6).decision == "reject"
    assert decide([0.0] * 6).decision == "reject"
    few = decide([0.5] * 4)
    assert few.decision == "inconclusive" and "at least 5 pairs" in few.reason
    lower = judge(_pairs([-0.1] * 6), higher_is_better=False)
    assert lower.decision == "promote" and lower.gain == pytest.approx(1 / 0.9 - 1)


def test_the_gate_cancels_drift_only_when_orders_are_balanced():
    # The second run of every pair is 5% faster; the candidate changes nothing.
    drift = [Pair("AB", 10.0, 10.5), Pair("BA", 10.5, 10.0)] * 3
    verdict = judge(drift, higher_is_better=True)
    assert verdict.decision == "reject" and verdict.gain == pytest.approx(0)
    assert verdict.order_effect == pytest.approx(2 * math.log(1.05))
    one_sided = judge([Pair("AB", 10.0, 10.5)] * 6, higher_is_better=True)
    assert one_sided.decision == "inconclusive"
    assert one_sided.order_effect is None


def test_sign_flip_p_values():
    assert sign_flip_p_value([1.0, 2.0, 3.0]) == 1 / 8
    assert sign_flip_p_value([1.0, -1.0]) == 3 / 4
    assert sign_flip_p_value([0.0, 0.0]) == 1.0
    assert 0 < sign_flip_p_value([1.0] * 20) < 1e-3
    rng = random.Random(1)
    rejected = sum(
        sign_flip_p_value([rng.gauss(0, 1) for _ in range(8)]) <= 0.05
        for _ in range(400)
    )
    assert rejected / 400 < 0.08  # The test keeps its 5% level.


@pytest.mark.parametrize("values", [("XY", 1.0, 1.0), ("AB", 0.0, 1.0)])
def test_invalid_pairs_are_rejected(values):
    with pytest.raises(ValueError):
        Pair(*values)


def test_simulation_errors_are_relative_to_the_measurements():
    result = compare_with_simulation(_pairs([0.1] * 4), 12.0, 12.6)
    assert result["baseline_error"] == pytest.approx(0.2)
    assert result["candidate_error"] == pytest.approx(12.6 / 11 - 1)
    assert result["simulated_change"] == pytest.approx(0.05)
    assert result["measured_change"] == pytest.approx(0.1)
    assert result["same_direction"] is True
    assert compare_with_simulation(_pairs([0.1] * 4), 12, 11)["same_direction"] is False


def test_ledger_reuses_only_runs_that_finished(tmp_path):
    ledger = Ledger(tmp_path / "out" / "ledger.jsonl")
    assert ledger.records() == [] and ledger.finished("k") is None
    ledger.append({"key": "k", "status": "failed"})
    assert ledger.finished("k") is None
    ledger.append({"key": "k", "status": "ok", "n": 1})
    ledger.append({"kind": "gate"})
    assert ledger.finished("k")["n"] == 1
    with pytest.raises(ValueError):
        ledger.append({"value": float("nan")})
    assert len(ledger.records()) == 3
    with ledger.path.open("a") as out:
        out.write("{broken\n")
    with pytest.raises(ValueError, match="ledger.jsonl:4"):
        ledger.records()


def test_hashes_follow_content(tmp_path):
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert stable_hash([1]) != stable_hash([2])
    assert source_version(tmp_path) == {"commit": None, "changes_sha256": None}


def test_simulator_files_are_hashed_where_the_simulator_finds_them(
    tmp_path, monkeypatch
):
    from sglang_simulator.simulation.manager import ConfigManager

    cwd, config_path = tmp_path / "cwd", tmp_path / "a" / "cfg" / "sim.json"
    files = {
        cwd / "both.json": "cwd",
        tmp_path / "a" / "both.json": "parent",
        tmp_path / "a" / "tables" / "replay.json": "table",
        tmp_path / "a" / "silicon" / "h100" / "perf.txt": "directory",
        config_path: "{}",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("PROFILES", "tables")
    found = {
        "both.json": cwd / "both.json",
        "tables/replay.json": tmp_path / "a" / "tables" / "replay.json",
        "silicon": tmp_path / "a" / "silicon",
    }
    for name, path in found.items():
        assert Path(ConfigManager.resolve_config_relative_path(name)) == path

    config = {
        "predictor": {
            "name": "replay",
            "database_path": "tables/replay.json",
            "stage_database_paths": ["both.json", "silicon"],
        },
        "kv_transfer_config": {"network_profiles": "$PROFILES/replay.json"},
    }

    def hashes():
        return simulator_files(config, config_path, cwd)

    before = hashes()
    assert set(before) == {*found, "$PROFILES/replay.json"}
    (tmp_path / "a" / "both.json").write_text("not the one that is loaded")
    assert hashes() == before
    for name, path in found.items():
        changed = path if path.is_file() else path / "h100" / "perf.txt"
        original = changed.read_text()
        changed.write_text("new")
        assert hashes()[name] != before[name]
        changed.write_text(original)
    # A table below a linked directory is loaded, so it counts too.
    linked = tmp_path / "elsewhere"
    linked.mkdir()
    (linked / "b200.txt").write_text("linked")
    (tmp_path / "a" / "silicon" / "link").symlink_to(linked)
    with_link = hashes()
    assert with_link["silicon"] != before["silicon"]
    (linked / "b200.txt").write_text("changed")
    assert hashes()["silicon"] != with_link["silicon"]

    config["kv_transfer_config"] = {"network_profiles": {"lan": {"alpha_us": 1}}}
    config["predictor"]["database_path"] = "gone.json"
    with pytest.raises(ValueError, match="missing file: gone.json"):
        hashes()


def test_source_version_sees_untracked_code(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(
            ["git", "-C", str(tmp_path), *identity, *args],
            check=True,
            capture_output=True,
        )

    git("init")
    git("commit", "--allow-empty", "-m", "root")
    clean = source_version(tmp_path)
    assert clean["commit"] and clean["changes_sha256"] is None
    (tmp_path / "ledger.jsonl").write_text("{}")
    assert source_version(tmp_path) == clean
    (tmp_path / "new.py").write_text("a = 1")
    first = source_version(tmp_path)["changes_sha256"]
    (tmp_path / "new.py").write_text("a = 2")
    assert first and source_version(tmp_path)["changes_sha256"] not in (None, first)


def test_settings_that_break_comparisons_are_rejected():
    good = {
        "scheduler": {"ignore_cpu_overhead": True},
        "kv_transfer_config": {"bandwidth_gbps": 1},
    }
    check_inputs(good, {"tp_size": 2})
    with pytest.raises(ValueError, match="ignore_cpu_overhead"):
        check_inputs({**good, "scheduler": {}})
    with pytest.raises(ValueError, match="ignore_cpu_overhead"):
        check_inputs({**good, "scheduler": {"ignore_cpu_overhead": "false"}})
    with pytest.raises(ValueError, match="kv_transfer_config"):
        check_inputs({**good, "kv_transfer_config": {}})
    with pytest.raises(ValueError, match="output_length"):
        check_inputs({**good, "output_length": {"distribution": "constant"}})
    with pytest.raises(ValueError, match="chunked_prefill_size"):
        check_inputs(good, {}, {"chunked_prefill_size": 1})


def test_workers_import_the_checkout_the_ledger_records(tmp_path, monkeypatch):
    stale = tmp_path / "installed"
    for package in ("sglang", "sglang_simulator"):
        (stale / package).mkdir(parents=True)
        (stale / package / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(stale))
    # Stand in for the interpreter: report the worker's imports, then fail.
    python = tmp_path / "python"
    python.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c "
        "'import importlib.util as u; print(*(u.find_spec(n).origin "
        'for n in ("sglang", "sglang_simulator"))); raise SystemExit(3)\'\n'
    )
    python.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python))
    with pytest.raises(SimulationFailed, match="exited with 3"):
        simulate({}, tmp_path / "log", timeout_s=60)
    root = Path(__file__).resolve().parents[3]
    assert (tmp_path / "log").read_text().split() == [
        str(root / "python" / "sglang" / "__init__.py"),
        str(root / "tools/sglang-simulator/src/sglang_simulator/__init__.py"),
    ]


def _fake_run(calls, outcome):
    def run(job, log_path, timeout_s):
        calls.append(job["candidate"])
        return outcome(job)

    return run


def _result(goodput_finish, converged=True):
    return {
        "replay": {"rounds": 2, "converged": converged, "residual_s": 0.0},
        "timelines": [_timeline("a", 0.0, goodput_finish, 0.5, 0.01)],
        "prefix_cache_hit": 0.5,
        "decode_kv_idle_token_s": 1.0,
    }


def test_search_ranks_records_and_reuses(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "source_version", lambda repo: {"commit": "c", "changes_sha256": None}
    )
    duration = {"early": 4.0, "prefill_start": 2.0, "prefill_complete": 3.0}

    def outcome(job):
        policy = job["candidate"]["decode_allocation_policy"]
        if policy == "prefill_complete" and len(calls) < 7:
            raise SimulationFailed("worker exited with -9; see log")
        return _result(
            duration[policy], converged=job["candidate"]["chunked_prefill_size"] > 1024
        )

    calls = []
    run = _fake_run(calls, outcome)
    assert cli.search(CONFIG, tmp_path, run=run) == 1
    assert len(calls) == 6
    report = (tmp_path / "report.md").read_text()
    ranked = [line for line in report.splitlines() if line.startswith("| ")][1:]
    assert ["prefill_start" in ranked[0], "early" in ranked[1]] == [True, True]
    assert len(ranked) == 2
    assert report.count("did not converge") == 2
    assert report.count("worker exited with -9") == 2

    # Finished candidates, converged or not, are reused; failed ones run again.
    assert cli.search(CONFIG, tmp_path, run=run) == 1
    assert len(calls) == 8
    assert "reused" in capsys.readouterr().out
    records = Ledger(tmp_path / "ledger.jsonl").records()
    assert [record["status"] for record in records].count("failed") == 2
    assert records[0]["metrics"]["gpus"] == 4

    # New code or inputs invalidate every record.
    monkeypatch.setattr(
        cli, "source_version", lambda repo: {"commit": "d", "changes_sha256": None}
    )
    cli.search(CONFIG, tmp_path, run=run)
    assert len(calls) == 14


def test_search_never_reuses_unversioned_code(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "source_version", lambda repo: {"commit": None, "changes_sha256": None}
    )
    calls = []
    run = _fake_run(calls, lambda job: _result(1.0))
    assert cli.search(CONFIG, tmp_path, run=run) == 0
    assert cli.search(CONFIG, tmp_path, run=run) == 0
    assert len(calls) == 12


def test_config_rejects_unknown_and_missing_fields(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_path": "m", "typo": 1}))
    with pytest.raises(ValueError, match="missing fields.*unknown fields"):
        cli.load_config(path)


def test_gate_command_compares_with_the_ledger(tmp_path, capsys):
    baseline = Candidate().as_dict()
    candidate = Candidate(decode_allocation_policy="prefill_start").as_dict()
    ledger = Ledger(tmp_path / "ledger.jsonl")
    # The last record has another workload, so it is no partner for the baseline.
    for arm, value, inputs in (
        (baseline, 1.0, "a"),
        (candidate, 1.2, "a"),
        (candidate, 9.0, "b"),
    ):
        ledger.append(
            {
                "kind": "simulation",
                "status": "ok",
                "candidate": arm,
                "inputs": inputs,
                "sglang": {"commit": "c"},
                "metrics": {"goodput_per_gpu": value},
            }
        )
    measurements = tmp_path / "measurements.json"
    measurements.write_text(
        json.dumps(
            {
                "metric": "goodput_per_gpu",
                "higher_is_better": True,
                "min_gain": 0.02,
                "baseline": baseline,
                "candidate": candidate,
                "pairs": [
                    {"order": pair.order, "baseline": 1.0, "candidate": 1.1}
                    for pair in _pairs([0.1] * 6)
                ],
            }
        )
    )
    command = ["gate", "--measurements", str(measurements)]
    assert cli.main([*command, "--ledger", str(ledger.path)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["verdict"]["decision"] == "promote"
    assert record["simulation"]["simulated_change"] == pytest.approx(0.2)
    assert ledger.records()[-1]["kind"] == "gate"
    assert cli.main(command) == 0
    assert json.loads(capsys.readouterr().out)["simulation"] is None
    assert len(ledger.records()) == 4


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"min_gian": 0.02}, r"unknown fields \['min_gian'\]"),
        ({"higher_is_better": "false"}, "must be true or false"),
        ({"metric": "p90_ttft_s"}, "wrong for p90_ttft_s"),
        ({"metric": "p90_ttft"}, "metric must be one of"),
        ({}, "baseline and candidate are the same"),
    ],
)
def test_gate_rejects_measurements_it_could_misread(tmp_path, fields, message):
    path = tmp_path / "measurements.json"
    data = {
        "metric": "goodput_per_gpu",
        "higher_is_better": True,
        "baseline": {},
        "candidate": {},
        "pairs": [{"order": "AB", "baseline": 1.0, "candidate": 1.1}],
    }
    path.write_text(json.dumps({**data, **fields}))
    with pytest.raises(ValueError, match=message):
        cli.gate(path, None)


def test_every_recorded_metric_has_a_direction():
    summary = summarize([_timeline("a", 0.0, 1.0, 0.5, 0.01)], SLO(1, 1), gpus=1)
    assert set(summary) - set(HIGHER_IS_BETTER) == {"requests", "gpus"}


def test_a_simulated_value_of_zero_is_compared_as_such(tmp_path):
    arms = {"baseline": Candidate(), "candidate": Candidate(router="power_of_two")}

    def record(arm, value, inputs):
        return {
            "kind": "simulation",
            "status": "ok",
            "candidate": arms[arm].as_dict(),
            "inputs": inputs,
            "sglang": None,
            "metrics": {"goodput_per_gpu": value},
        }

    records = [
        record("baseline", 5.0, "old"),
        record("candidate", 6.0, "old"),
        record("baseline", 0.0, "new"),
        record("candidate", 2.0, "new"),
    ]
    assert cli._simulated_arms(records, arms, "goodput_per_gpu") == (0.0, 2.0)
    result = compare_with_simulation(_pairs([0.1] * 2), 0.0, 2.0)
    assert result["baseline_error"] == -1
    assert result["simulated_change"] is result["same_direction"] is None
