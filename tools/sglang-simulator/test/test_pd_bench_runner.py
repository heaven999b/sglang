"""PD routing, transport, wave and clock contracts; real startup is covered by E2E."""

import asyncio
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.sglang import disaggregation
from sglang_simulator.simulation.sglang.kv_transfer import (
    KVTransferEstimator,
    load_network_profiles,
)
from sglang_simulator.simulation.sglang.kv_waves import (
    PrefillChunk,
    RequestWaves,
    Wave,
    late_bootstrap,
    plan_kv_transfers,
    resolve_wave_options,
    room_transfer_queue,
    schedule_transfers,
    waves_from_chunks,
)
from sglang_simulator.simulation.types import RequestStats


@pytest.mark.parametrize("cancel", [False, True])
def test_pd_failure_drains_all_instance_request_tasks(monkeypatch, cancel):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.bench_runner import _gather_with_cleanup

    async def check():
        started = asyncio.Event()
        cleaned = []
        tasks = []
        error = RuntimeError("instance failed")

        async def request():
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.append("request")

        async def waiting_instance():
            try:
                await _gather_with_cleanup(request())
            finally:
                cleaned.append("instance")

        async def failing_instance():
            await started.wait()
            raise error

        tasks.append(asyncio.create_task(waiting_instance()))
        if cancel:
            parent = asyncio.create_task(_gather_with_cleanup(*tasks))
            await started.wait()
            parent.cancel()
            with pytest.raises(asyncio.CancelledError):
                await parent
        else:
            tasks.append(asyncio.create_task(failing_instance()))
            with pytest.raises(RuntimeError) as exc:
                await _gather_with_cleanup(*tasks)
            assert exc.value is error
        assert cleaned == ["request", "instance"]
        assert all(task.done() for task in tasks)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(check())


def test_pd_gather_keeps_result_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.bench_runner import _gather_with_cleanup

    async def check():
        async def value(index):
            await asyncio.sleep(0)
            return index

        assert await _gather_with_cleanup(value(0), value(1)) == [0, 1]
        assert await _gather_with_cleanup() == []

    asyncio.run(check())


@pytest.mark.parametrize("ignore_cpu_overhead", [False, True])
def test_pd_blocking_is_rejected_before_starting_instances(
    monkeypatch, ignore_cpu_overhead
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator import pd_bench_runner

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(
        pd_bench_runner.ConfigManager,
        "ignore_cpu_overhead",
        lambda: ignore_cpu_overhead,
    )
    router_factory = Mock(side_effect=AssertionError("router must not be built"))
    engine_factory = Mock(side_effect=AssertionError("engine must not start"))
    monkeypatch.setattr(pd_bench_runner, "PDRouter", router_factory)
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", engine_factory)
    with pytest.raises(ValueError, match="two-pass PD benchmark requires OFFLINE"):
        pd_bench_runner.PDDisaggBenchmarkRunner(object(), object())
    router_factory.assert_not_called()
    engine_factory.assert_not_called()


@pytest.mark.parametrize("pools", [([], [object()]), ([object()], [])])
def test_pd_validates_both_pools_before_starting(monkeypatch, pools):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    factory = Mock()
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)
    with pytest.raises(ValueError, match="at least one instance per role"):
        pd_bench_runner.PDDisaggBenchmarkRunner(*pools, router=object())
    factory.assert_not_called()


@pytest.mark.parametrize("fail_at", [1, 3])
def test_pd_startup_failure_closes_previous_instances(monkeypatch, fail_at):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    started, closed = [], []
    startup_error = RuntimeError("startup failed")

    def start(args, output_dir):
        if len(started) == fail_at:
            raise startup_error
        started.append(output_dir)

        def shutdown():
            closed.append(output_dir)
            if output_dir == started[-1]:
                raise ValueError("cleanup failed")

        return SimpleNamespace(shutdown=shutdown)

    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", start)
    with pytest.raises(RuntimeError) as exc:
        pd_bench_runner.PDDisaggBenchmarkRunner(
            [object(), object()], [object(), object()], router=object()
        )
    assert exc.value is startup_error
    assert len(started) == fail_at
    assert closed == started[::-1]


@pytest.mark.parametrize("tokens", [None, [1, 2]])
def test_pd_prepares_independent_requests_with_unique_ids(monkeypatch, tokens):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    shared = GenericRequest(
        prompt="test prompt" if tokens is None else None, token_ids=tokens
    )
    explicit = GenericRequest(prompt="explicit", extra_args={"rid": "pd-0"})
    dataset = SimpleDataset(reqs=[shared, shared, explicit])
    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner._rng = Mock()
    runner._rng.randint.side_effect = [10, 11, 12]

    def run(_, workload):
        first, second, third = workload
        assert first is not second and first is not shared and third is not explicit
        assert first.prompt == second.prompt == shared.prompt
        if tokens is not None:
            first.token_ids[:] = [1]
            assert second.token_ids == shared.token_ids == [1, 2]
        assert [req.extra_args["rid"] for req in workload] == ["pd-3", "pd-1", "pd-0"]
        assert [req.extra_args["bootstrap_room"] for req in workload] == [10, 11, 12]
        first.custom_params["created_time"] = 5.0
        assert second.custom_params == {}
        raise RuntimeError("benchmark failed")

    runner._benchmark_rounds = run
    with pytest.raises(RuntimeError, match="benchmark failed"):
        runner.benchmark(BenchmarkConfig(), dataset)
    assert shared.extra_args == shared.custom_params == explicit.custom_params == {}
    assert explicit.extra_args == {"rid": "pd-0"}


@pytest.mark.parametrize("rid", ["duplicate", "", 123])
def test_pd_validates_explicit_ids_before_running(monkeypatch, rid):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    request = GenericRequest(prompt="text", extra_args={"rid": rid})
    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner._benchmark_rounds = Mock()
    with pytest.raises(ValueError, match="PD request id"):
        runner.benchmark(BenchmarkConfig(), SimpleDataset(reqs=[request, request]))
    runner._benchmark_rounds.assert_not_called()


@pytest.mark.parametrize("origin", [0.0, 100.0, 1_700_000_000.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_pd_metrics_are_time_translation_invariant(monkeypatch, origin, reverse):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    stats = [
        RequestStats(
            rid=f"r-{i}",
            created_time=origin + i,
            queue_start=origin + i,
            queue_end=origin + i + 0.25,
            last_event_time=origin + i + 2,
            input_length=4,
            output_length=2,
            gen_token_latencies=[1.0, 1.0],
            kv_prefill_chunks=[{"t": origin + i + 1, "extend_end": 4}],
        )
        for i in range(2)
    ]
    if reverse:
        stats.reverse()
    before = [asdict(stat) for stat in stats]
    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner.prefill_runners = runner.decode_runners = [object()]
    runner._run_pass = Mock(return_value=([{}], {}))
    runner.annotate_kv_transfers = Mock(return_value=2)
    runner.build_combined_request_stats = Mock(return_value=stats)
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[1],
                input_length=1,
                output_length=2,
                extra_args={"rid": f"r-{i}"},
            )
            for i in range(2)
        ]
    )
    runner.carry_prefill_end_to_decode = Mock(return_value=(list(dataset), []))

    metrics = runner._simulate(BenchmarkConfig(), dataset)
    assert metrics["duration"] == pytest.approx(3.0)
    assert metrics["request_throughput"] == pytest.approx(2 / 3)
    assert metrics["input_throughput"] == pytest.approx(8 / 3)
    assert metrics["output_throughput"] == pytest.approx(4 / 3)
    assert metrics["concurrency"] == pytest.approx(4 / 3)
    assert metrics["max_concurrent_requests"] == 2
    assert metrics["mean_ttft_ms"] == pytest.approx(1000)
    assert metrics["mean_tpot_ms"] == pytest.approx(1000)
    assert [asdict(stat) for stat in runner.request_stats] == before


def test_pd_empty_workload_runs_both_passes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    runner = object.__new__(PDDisaggBenchmarkRunner)
    # Engines are never touched: an empty pass must return before using them.
    runner.prefill_runners = runner.decode_runners = [object()]
    runner.routes = runner.transfers = {}
    runner.annotate_kv_transfers = Mock(return_value=None)
    metrics = runner._simulate(BenchmarkConfig(), SimpleDataset(reqs=[]))
    assert metrics["completed"] == 0
    assert metrics["request_throughput"] == 0
    assert metrics["prefill"] == metrics["decode"] == [None]
    assert runner.request_stats == []
    assert metrics["prefill_rebased"] == metrics["paired_requests"] == 0
    assert (
        metrics["missing_prefill_request_ids"]
        == metrics["missing_decode_request_ids"]
        == []
    )


def test_pd_reports_missing_stats_by_role(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    def stat(rid, offset):
        return asdict(
            RequestStats(
                rid=rid,
                created_time=offset,
                queue_start=offset,
                queue_end=offset + 0.25,
                last_event_time=offset + 1.0,
                input_length=1,
                output_length=2,
                gen_token_latencies=[1.0],
            )
        )

    dataset = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[1], input_length=1, output_length=2, extra_args={"rid": rid}
            )
            for rid in ("ok", "no-prefill", "no-decode")
        ]
    )
    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner.prefill_runners = runner.decode_runners = [object()]
    runner.routes = {rid: (0, 0) for rid in ("ok", "no-prefill", "no-decode")}
    runner.transfers = {}
    runner.decode_allocation_policy = "early"
    runner.model_decode_reservation = False
    runner.annotate_kv_transfers = Mock(return_value=None)

    def run_pass(_, role, config, requests):
        rids = [req.extra_args["rid"] for req in requests]
        if role == 0:
            assert rids == ["ok", "no-prefill", "no-decode"]
            return [{}], {rid: stat(rid, 0.0) for rid in ("ok", "no-decode")}
        assert rids == ["ok", "no-decode"]
        assert all(req.custom_params["created_time"] == 1.0 for req in requests)
        return [{}], {"ok": stat("ok", 1.0)}

    runner._run_pass = run_pass
    metrics = runner._simulate(BenchmarkConfig(), dataset)
    assert metrics["completed"] == metrics["paired_requests"] == 1
    assert metrics["prefill_rebased"] == 2
    assert metrics["missing_prefill_request_ids"] == ["no-prefill"]
    assert metrics["missing_decode_request_ids"] == ["no-decode"]
    assert runner.get_request_stats()[0]["rid"] == "ok"


@pytest.mark.parametrize(
    ("decode_last_event", "expected_completion"),
    [(1.0, 1.2), (1.8, 1.8)],
    ids=["single-token-transfer-wait", "multi-token-decode"],
)
def test_routing_feedback_keeps_decode_load_until_admission(
    monkeypatch, decode_last_event, expected_completion
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import (
        PDDisaggBenchmarkRunner,
        _InstancePool,
    )

    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner.router = SimpleNamespace(end_times=None)
    runner.routing_rounds = 2
    runner.routes = {"r": (0, 0)}
    runner.prefill_stats = {"r": {"last_event_time": 1.0}}
    runner.decode_stats = {
        "r": {"last_event_time": decode_last_event, "queue_end": 1.2}
    }
    runner.route_requests = Mock()
    runner.flush_cache = Mock()
    runner._simulate = Mock(return_value={"completed": 1})
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[1, 2, 3, 4],
                input_length=4,
                output_length=1 if decode_last_event == 1.0 else 2,
                custom_params={"created_time": 0.0},
                extra_args={"rid": "r"},
            )
        ]
    )

    result = runner._benchmark_rounds(
        BenchmarkConfig(ignore_request_timestamp=False), dataset
    )

    assert result == {"completed": 1}
    assert runner.route_requests.call_count == 2
    assert runner.route_requests.call_args_list[0].args[1] is None
    feedback = runner.route_requests.call_args_list[1].args[1]["r"]
    assert feedback == {"prefill": 1.0, "decode": expected_completion}
    runner.flush_cache.assert_called_once_with()

    prefill, decode = _InstancePool(["prefill"]), _InstancePool(["decode"])
    prefill.dispatched(0, 0.0, feedback["prefill"])
    decode.dispatched(0, 0.0, feedback["decode"])
    assert prefill.workers_at(1.1)[0].active_requests == 0
    assert decode.workers_at(1.1)[0].active_requests == 1
    assert decode.workers_at(expected_completion)[0].active_requests == 0


@pytest.mark.parametrize("host", [None, "caller-provided-host"])
def test_bootstrap_endpoints_identify_pd_and_preserve_existing_values(
    monkeypatch, host
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner._rng = Mock()
    runner._rng.randint.return_value = 42
    extra = (
        {}
        if host is None
        else {"bootstrap_host": host, "bootstrap_port": 9000, "bootstrap_room": 7}
    )
    req = GenericRequest(
        token_ids=[1], input_length=1, output_length=2, extra_args=extra
    )
    dataset = SimpleDataset(reqs=[req])
    runner.assign_bootstrap_endpoints(dataset)
    assert req.extra_args["bootstrap_host"] == (host or "127.0.0.1")
    assert req.extra_args["bootstrap_room"] == (7 if host else 42)
    if host:
        assert req.extra_args["bootstrap_port"] == 9000
    endpoints = dict(req.extra_args)
    runner.assign_bootstrap_endpoints(dataset)
    assert req.extra_args == endpoints


@pytest.mark.parametrize("decode_latencies", [(), (0.2,)])
def test_single_token_handoff_is_not_counted_twice(monkeypatch, decode_latencies):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    prefill = {"gen_token_latencies": [1.0]}
    decode = {
        "output_length": 1,
        "created_time": 1.0,
        "queue_end": 1.2,
        "gen_token_latencies": list(decode_latencies),
    }
    latencies, wait = PDDisaggBenchmarkRunner._merge_gen_token_latencies(
        prefill, decode
    )
    assert latencies == pytest.approx([1.2])
    assert wait == pytest.approx(0.2)
    assert decode["gen_token_latencies"] == list(decode_latencies)


@pytest.mark.parametrize(
    ("output_length", "decode_latencies", "expected"),
    [
        # Decode started at 0.4 and ran its first token from 1.2 to 1.5. Prefill
        # already counts up to 1.0, so TTFT gains 0.2 and the next token 0.3.
        (3, [1.1, 0.1], [1.2, 0.3, 0.1]),
        (1, [0.8], [1.2]),
    ],
)
def test_early_decode_start_does_not_count_prefill_twice(
    monkeypatch, output_length, decode_latencies, expected
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    decode = {
        "output_length": output_length,
        "created_time": 0.4,
        "queue_end": 1.2,
        "gen_token_latencies": decode_latencies,
    }
    latencies, wait = PDDisaggBenchmarkRunner._merge_gen_token_latencies(
        {"gen_token_latencies": [1.0]}, decode, prefill_end=1.0
    )
    assert latencies == pytest.approx(expected)
    assert wait == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("num_prefill", "num_decode"), [(1, 1), (2, 1), (1, 2), (2, 2), (1, 3)]
)
def test_recorded_routes_preserve_all_xpyd_assignments(
    monkeypatch, num_prefill, num_decode
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import RecordedPDRouter

    routes = {f"r{i}": (i % num_prefill, i % num_decode) for i in range(6)}
    requests = [
        GenericRequest(
            token_ids=[1], input_length=1, output_length=1, extra_args={"rid": rid}
        )
        for rid in reversed(routes)
    ]
    router = RecordedPDRouter(routes)
    assert router.assign(requests, num_prefill, num_decode) == [
        routes[r.extra_args["rid"]] for r in requests
    ]
    assert router.end_times == {}


@pytest.mark.parametrize("pair", [(2, 0), (0, -1), (True, 0), (0,), "00"])
def test_recorded_routes_reject_invalid_assignment(monkeypatch, pair):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import RecordedPDRouter

    req = GenericRequest(
        token_ids=[1], input_length=1, output_length=1, extra_args={"rid": "r"}
    )
    with pytest.raises(ValueError):
        RecordedPDRouter({"r": pair}).assign([req], 2, 2)
    with pytest.raises(ValueError, match="request id"):
        RecordedPDRouter({}).assign([req], 2, 2)
    with pytest.raises(ValueError, match="request id"):
        RecordedPDRouter({"r": (0, 0)}).assign([req, req], 2, 2)


def test_thin_router_rejects_unmodelled_signals_and_invalid_time(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.pd_bench_runner import PDRouter

    with pytest.raises(ValueError, match="policy arguments"):
        PDRouter(cache_threshold=0.3)
    router = PDRouter()
    req = GenericRequest(token_ids=[1], input_length=1, output_length=1)
    for key in ("routing_prefix", "routing_engine_loads"):
        req.custom_params = {key: {}}
        with pytest.raises(ValueError, match="do not replay"):
            router.assign([req], 1, 1)
    for time in (-1, float("nan"), float("inf")):
        req.custom_params = {"created_time": time}
        with pytest.raises(ValueError, match="created_time"):
            router.assign([req], 1, 1)


def module(monkeypatch, name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, result)
    return result


def test_class_registration_defers_transport_until_runtime_start(monkeypatch):
    from sglang_simulator.simulation.sglang import hook_bootstrap

    events = []
    monkeypatch.setattr(hook_bootstrap, "_HOOKS_INSTALLED", False)
    monkeypatch.setattr(
        hook_bootstrap.sgl_kernel_hook, "install_load_utils_stub", lambda: None
    )
    monkeypatch.setattr(
        hook_bootstrap.sglang_simulator_hook,
        "install_class_hooks",
        lambda hooks: events.append("classes"),
    )
    monkeypatch.setattr(
        disaggregation, "install_transport_hooks", lambda: events.append("transport")
    )
    hook_bootstrap.install_simulator_hooks()
    hook_bootstrap.install_simulator_hooks()
    assert events == ["classes"]
    hook_bootstrap.install_simulator_runtime_hooks()
    assert events == ["classes", "transport"]


@pytest.mark.parametrize(
    "entry,module_name,needs_transport",
    [
        ("scheduler", "sglang.srt.managers.scheduler", True),
        ("detokenizer", "sglang.srt.managers.detokenizer_manager", False),
    ],
)
def test_worker_entry_installs_hooks_before_calling_runtime(
    monkeypatch, entry, module_name, needs_transport
):
    from sglang_simulator.simulation.sglang import hook_bootstrap

    events = []
    monkeypatch.setattr(
        hook_bootstrap, "install_simulator_hooks", lambda: events.append("classes")
    )
    monkeypatch.setattr(
        hook_bootstrap,
        "install_simulator_runtime_hooks",
        lambda: events.extend(["classes", "transport"]),
    )

    def worker(*args, **kwargs):
        assert events == (["classes", "transport"] if needs_transport else ["classes"])
        events.append("worker")
        return args, kwargs

    module(monkeypatch, module_name, **{f"run_{entry}_process": worker})
    result = getattr(hook_bootstrap, f"run_simulator_{entry}_process")("arg", rank=1)
    assert result == (("arg",), {"rank": 1})
    assert events[-1] == "worker"


@pytest.fixture
def transport_modules(monkeypatch):
    calls = []
    classes = SimpleNamespace(
        BOOTSTRAP_SERVER="bootstrap",
        MANAGER="manager",
        SENDER="sender",
        RECEIVER="receiver",
        KVARGS="args",
    )

    class FakeManager:
        def __init__(
            self, args, disaggregation_mode, server_args, is_mla_backend=False
        ):
            self.kv_args = args

    def get_kv_class(backend, kind):
        calls.append((backend, kind))
        return FakeManager if kind == classes.MANAGER else (backend, kind)

    def init_engine(*, gpu_id):
        calls.append(("engine", gpu_id))

    mode = SimpleNamespace(disaggregation_mode="prefill")
    module(monkeypatch, "sglang")
    module(monkeypatch, "sglang.srt")
    module(monkeypatch, "sglang.srt.distributed")
    utils = module(
        monkeypatch,
        "sglang.srt.disaggregation.utils",
        get_kv_class=get_kv_class,
        KVClassType=classes,
        TransferBackend=SimpleNamespace(FAKE="fake"),
    )
    module(monkeypatch, "sglang.srt.disaggregation", utils=utils)
    engine = module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators.mooncake_transfer_engine",
        maybe_init_shared_mooncake_transfer_engine=init_engine,
    )
    module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators",
        mooncake_transfer_engine=engine,
    )
    module(monkeypatch, "sglang.srt.runtime_context", get_disagg=lambda: mode)
    monkeypatch.setattr(disaggregation, "_TRANSPORT_HOOKS_INSTALLED", False)
    return utils, engine, mode, calls, get_kv_class, init_engine


def test_inactive_hooks_preserve_production_functions(transport_modules):
    utils, engine, _, _, original, init = transport_modules
    assert utils.get_kv_class is original
    assert engine.maybe_init_shared_mooncake_transfer_engine is init


def test_simulator_uses_fake_classes_without_engine(transport_modules):
    utils, engine, mode, calls, _, _ = transport_modules
    disaggregation.install_transport_hooks()
    disaggregation.install_transport_hooks()
    for kind in ("args", "sender", "receiver"):
        assert utils.get_kv_class("mooncake", kind) == ("fake", kind)
    manager_class = utils.get_kv_class("mooncake", "manager")
    manager = manager_class(
        "args",
        "prefill",
        SimpleNamespace(disaggregation_decode_allocation_policy="early"),
    )
    assert manager.kv_args == "args"
    assert manager.deferred_bootstrap is None
    bootstrap = utils.get_kv_class("mooncake", "bootstrap")(host="localhost", port=0)
    bootstrap.shutdown()
    for role in ("prefill", "decode"):
        mode.disaggregation_mode = role
        engine.maybe_init_shared_mooncake_transfer_engine(gpu_id=0)
    assert all(call[0] == "fake" for call in calls)
    mode.disaggregation_mode = "null"
    engine.maybe_init_shared_mooncake_transfer_engine(gpu_id=0)
    assert calls[-1] == ("engine", 0)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_simulated_manager_rejects_unmodelled_allocation(transport_modules, role):
    utils, _, _, _, original, _ = transport_modules
    original_manager = original("fake", "manager")
    disaggregation.install_transport_hooks()
    manager_class = utils.get_kv_class("mooncake", "manager")
    assert issubclass(manager_class, original_manager)
    assert not hasattr(original_manager, "deferred_bootstrap")
    with pytest.raises(ValueError, match="does not model decode allocation policy"):
        manager_class(
            None,
            role,
            SimpleNamespace(disaggregation_decode_allocation_policy="just_in_time"),
        )


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_offline_manager_accepts_prefill_complete(transport_modules, role):
    utils, *_ = transport_modules
    disaggregation.install_transport_hooks()
    manager = utils.get_kv_class("mooncake", "manager")(
        "args",
        role,
        SimpleNamespace(disaggregation_decode_allocation_policy="prefill_complete"),
    )
    # The deferred handoff is modelled by the KV plan and the Decode gate.
    assert manager.kv_args == "args"
    assert manager.deferred_bootstrap is None


@pytest.mark.parametrize(
    ("policy", "blocking", "message"),
    [
        ("early", False, None),
        ("early", True, None),
        ("prefill_complete", False, None),
        ("prefill_complete", True, "BLOCKING PD simulation requires"),
        ("just_in_time", False, "does not model"),
    ],
)
def test_allocation_policy_support_by_mode(policy, blocking, message):
    if message is None:
        disaggregation.check_allocation_policy(policy, blocking=blocking)
    else:
        with pytest.raises(ValueError, match=message):
            disaggregation.check_allocation_policy(policy, blocking=blocking)


@pytest.mark.parametrize("method", ["_poll_with_metadata_gate", "_poll_with_staging"])
def test_transfer_gate_handles_req_list_without_extend(monkeypatch, method):
    polls = SimpleNamespace(Success=1, Transferring=2, Failed=0)
    module(monkeypatch, "sglang.srt.disaggregation.base.conn", KVPoll=polls)
    clock = [0.0]
    pending = {}
    state = disaggregation.StateManager
    monkeypatch.setattr(state, "get_global_clock", lambda: clock[0])
    monkeypatch.setattr(state, "get_pending_transfer_completion", pending.get)
    monkeypatch.setattr(state, "set_pending_transfer_completion", pending.__setitem__)
    monkeypatch.setattr(
        state, "clear_pending_transfer_completion", lambda rid: pending.pop(rid, None)
    )

    class Queue:
        def _poll_with_metadata_gate(self):
            return [polls.Success]

        def _poll_with_staging(self):
            return [polls.Success]

    req = SimpleNamespace(
        rid="r",
        sampling_params=SimpleNamespace(
            custom_params={"simulation": {"created_time": 0, "kv_xfer_visible_s": 5}}
        ),
    )
    disaggregation.C_DecodeTransferQueueHook.hook(Queue)
    queue = Queue()
    queue.queue = SimpleNamespace(items=lambda: [SimpleNamespace(req=req)])
    assert getattr(queue, method)() == [polls.Transferring]
    assert pending == {"r": 5}
    clock[0] = 4
    assert getattr(queue, method)() == [polls.Transferring]
    clock[0] = 5
    assert getattr(queue, method)() == [polls.Success]
    assert pending == {}


# The planned handoff ends 5 s after the decode-pass arrival (created_time 0).
_LATE_STEPS = {
    "kv_xfer_late_steps": "[[1.0, 5.0], [4.0, 6.0]]",
    "kv_xfer_after_alloc_s": 2.0,
}


@pytest.mark.parametrize(
    ("late", "allocated_at", "done"),
    [
        # No reservation model: the plan stands whenever Decode allocates.
        ({}, 4.0, 5.0),
        # The KV needs 3 s after the allocation, which the plan may hide.
        ({"kv_xfer_after_alloc_s": 3.0}, 0.0, 5.0),
        ({"kv_xfer_after_alloc_s": 3.0}, 2.0, 5.0),
        ({"kv_xfer_after_alloc_s": 3.0}, 4.0, 7.0),
        # prefill_complete: nothing is sent before the allocation.
        ({"kv_xfer_after_alloc_s": 5.0}, 0.0, 5.0),
        ({"kv_xfer_after_alloc_s": 5.0}, 2.0, 7.0),
        # prefill_start: chunks end at 1 s and 4 s; a send starts with the next.
        (_LATE_STEPS, 0.5, 5.0),
        (_LATE_STEPS, 1.0, 5.0),
        (_LATE_STEPS, 1.5, 6.0),
        (_LATE_STEPS, 4.0, 6.0),
        (_LATE_STEPS, 4.5, 6.5),
    ],
)
def test_transfer_gate_charges_a_late_allocation(monkeypatch, late, allocated_at, done):
    polls = SimpleNamespace(Success=1, Transferring=2, Failed=0)
    module(monkeypatch, "sglang.srt.disaggregation.base.conn", KVPoll=polls)
    clock = [allocated_at]
    pending = {}
    state = disaggregation.StateManager
    monkeypatch.setattr(state, "get_global_clock", lambda: clock[0])
    monkeypatch.setattr(state, "get_pending_transfer_completion", pending.get)
    monkeypatch.setattr(state, "set_pending_transfer_completion", pending.__setitem__)
    monkeypatch.setattr(
        state, "clear_pending_transfer_completion", lambda rid: pending.pop(rid, None)
    )

    class Queue:
        def _poll_with_metadata_gate(self):
            return [polls.Success]

        def _poll_with_staging(self):
            return [polls.Success]

    simulation = {"created_time": 0, "kv_xfer_visible_s": 5, **late}
    stats = RequestStats(rid="r")
    monkeypatch.setattr(
        disaggregation.request_stats_manager, "get_req_stats", lambda rid: stats
    )
    req = SimpleNamespace(
        rid="r",
        sampling_params=SimpleNamespace(custom_params={"simulation": simulation}),
    )
    disaggregation.C_DecodeTransferQueueHook.hook(Queue)
    queue = Queue()
    queue.queue = SimpleNamespace(items=lambda: [SimpleNamespace(req=req)])
    # The first poll comes right after Decode allocated the request's KV.
    assert queue._poll_with_metadata_gate() == [polls.Transferring]
    assert pending == {"r": done}
    clock[0] = done - 0.01
    assert queue._poll_with_metadata_gate() == [polls.Transferring]
    clock[0] = done
    assert queue._poll_with_metadata_gate() == [polls.Success]
    assert stats.decode_alloc_wait_s == allocated_at


@pytest.mark.parametrize("raises", [False, True])
def test_sender_hook_restores_request_host(monkeypatch, raises):
    module(monkeypatch, "sglang.srt.disaggregation.mode", FAKE_BOOTSTRAP_HOST="fake")

    class Queue:
        def create_sender(self, req):
            assert req.bootstrap_host == "fake"
            if raises:
                raise RuntimeError("sender failed")
            req.disagg_kv_sender = SimpleNamespace(waiting_timeout=60)
            return None

    disaggregation.C_PrefillBootstrapQueueHook.hook(Queue)
    req = SimpleNamespace(bootstrap_host="original", disagg_kv_sender=None)
    if raises:
        with pytest.raises(RuntimeError, match="sender failed"):
            Queue().create_sender(req)
    else:
        assert Queue().create_sender(req) is None
        assert req.disagg_kv_sender.waiting_timeout == float("inf")
    assert req.bootstrap_host == "original"


def test_launcher_import_defers_runtime_platform_resolution():
    env = os.environ.copy()
    env.pop("SGLANG_USE_CPU_ENGINE", None)
    env.update(CUDA_VISIBLE_DEVICES="", SGLANG_PLATFORM="custom")
    root = Path(__file__).parents[3]
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(root / "tools/sglang-simulator/src"),
            str(root / "python"),
            env.get("PYTHONPATH", ""),
        ]
    )
    script = (
        "import sys\n"
        "from sglang_simulator.simulation.sglang import launch_server, disaggregation\n"
        "assert 'sglang.srt.disaggregation.utils' not in sys.modules\n"
        "assert not disaggregation._TRANSPORT_HOOKS_INSTALLED\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


PROFILES = {
    "RDMA": {
        "alpha_us": 100.0,
        "bandwidth_gbps": 10.0,
        "excursion": {
            "later_wave_exc_scale": 0.1,
            "bands": [
                {"max_bytes": 1_000_000, "probability": 0.2, "magnitude_s": {0.001: 1}},
                {"probability": 0.5, "magnitude_s": {0.002: 0.5, 0.02: 0.5}},
            ],
        },
    },
    "TCP": {"alpha_us": 1000.0, "bandwidth_gbps": 2.0},
}


def _network(name, **config):
    return {"network": name, "network_profiles": PROFILES, **config}


def schedule_edge(requests, estimator, **kwargs):
    return schedule_transfers({None: requests}, estimator, **kwargs)


class _FixedEstimator:
    def __init__(self, service=1.0, excursion=0.0):
        self.service = service
        self.excursion = excursion

    def est_service_dur(self, nbytes: int) -> float:
        return self.service

    def est_excursion(self, nbytes: int, req_id: str, wave_index: int) -> float:
        return self.excursion


def _options(**config):
    return resolve_wave_options(
        config, chunked_prefill_size=8192, page_size=256, bytes_per_token=1.0
    )


def _request(req_id: str, emits=(0.0,), prefill_end=0.0):
    return RequestWaves(
        req_id=req_id,
        waves=[Wave(req_id, index, emit, 1, 1) for index, emit in enumerate(emits)],
        prefill_end=prefill_end,
    )


def _waves(chunks, input_length, **config):
    return waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=input_length,
        options=_options(**config),
    )


def _draws(estimator, req_id="r"):
    return [
        estimator.est_excursion(32_000_000, req_id=req_id, wave_index=index)
        for index in range(3)
    ]


def test_chunking_follows_serving_and_defaults_are_neutral():
    assert _options().enabled is True
    assert _options().bootstrap_alpha_s == 0.0
    assert _options(chunked_prefill=False).enabled is False
    serving_disabled = resolve_wave_options(
        {"chunked_prefill": True},
        chunked_prefill_size=-1,
        page_size=256,
        bytes_per_token=1.0,
    )
    assert serving_disabled.enabled is False


def test_schedule_validation():
    with pytest.raises(ValueError, match="max_inflight_waves"):
        schedule_edge([], _FixedEstimator(), max_inflight_waves=0)
    for visible_scale in (-0.01, 1.01):
        with pytest.raises(ValueError, match="visible_scale"):
            schedule_edge([], _FixedEstimator(), visible_scale=visible_scale)


def test_width_boundary_and_fifo_order():
    requests = [_request(req_id) for req_id in ("a", "b", "c")]
    scheduled = schedule_edge(requests, _FixedEstimator(), max_inflight_waves=2)
    assert [scheduled[r].first_start for r in "abc"] == [0.0, 0.0, 1.0]


def test_same_request_waves_are_serial_without_reserving_another_slot():
    scheduled = schedule_edge(
        [_request("a", emits=(0.0, 0.0)), _request("b")],
        _FixedEstimator(),
        max_inflight_waves=2,
    )
    assert scheduled["a"].first_start == 0.0
    assert scheduled["a"].last_done == 2.0
    assert scheduled["a"].send_s == 2.0
    assert scheduled["b"].first_start == 0.0


def test_visible_scale_changes_only_visible_wait():
    estimator = _FixedEstimator(service=1.0, excursion=0.5)
    full = schedule_edge([_request("a")], estimator)["a"]
    scaled = schedule_edge([_request("a")], estimator, visible_scale=0.7)["a"]
    assert (full.service_s, full.excursion_s, full.send_s) == (1.0, 0.5, 1.5)
    assert (scaled.service_s, scaled.excursion_s, scaled.send_s) == (1.0, 0.5, 1.5)
    assert full.last_done == scaled.last_done == 1.5
    assert scaled.visible_s == pytest.approx(0.7 * full.visible_s)


class _LinearEstimator:
    def est_service_dur(self, nbytes: int) -> float:
        return 0.5 + nbytes

    def est_excursion(self, nbytes: int, req_id: str, wave_index: int) -> float:
        return 0.0


def _flow(req_id, src, dst, emit=0.0):
    return RequestWaves(
        req_id=req_id,
        waves=[Wave(req_id, 0, emit, 1, 1)],
        prefill_end=0.0,
        src=src,
        dst=dst,
    )


@pytest.mark.parametrize(
    ("a", "b", "done"),
    [
        (("q0", "p0", "d0"), ("q1", "p0", "d1"), 2.5),
        (("q0", "p0", "d0"), ("q1", "p1", "d0"), 2.5),
        (("q0", "p0", "d0"), ("q1", "p1", "d1"), 1.5),
        (("q0", "p0", "d0"), ("q0", "p0", "d0"), 1.5),
    ],
)
def test_queues_share_node_bandwidth_but_alpha_is_not_shared(a, b, done):
    queues = {}
    for req_id, (queue, src, dst) in zip("ab", (a, b)):
        queues.setdefault(queue, []).append(_flow(req_id, src, dst))
    scheduled = schedule_transfers(queues, _LinearEstimator(), max_inflight_waves=2)
    for req_id in "ab":
        assert scheduled[req_id].first_start == 0.0
        assert scheduled[req_id].last_done == pytest.approx(done)
        assert scheduled[req_id].send_s == pytest.approx(done)


def test_an_excursion_stretches_with_the_shared_bytes():
    class _Slow(_LinearEstimator):
        def est_excursion(self, nbytes, req_id, wave_index):
            return 0.5

    alone = schedule_transfers({"q0": [_flow("a", "p0", "d0")]}, _Slow())
    shared = schedule_transfers(
        {"q0": [_flow("a", "p0", "d0")], "q1": [_flow("b", "p0", "d1")]}, _Slow()
    )
    assert alone["a"].last_done == 2.0
    assert shared["a"].last_done == pytest.approx(3.5)
    assert shared["a"].excursion_s == 0.5


def test_shared_rate_follows_the_queues_moving_at_each_moment():
    scheduled = schedule_transfers(
        {"q0": [_flow("a", "p0", "d0")], "q1": [_flow("b", "p0", "d1", emit=0.5)]},
        _LinearEstimator(),
    )
    assert scheduled["a"].last_done == pytest.approx(2.0)
    assert scheduled["b"].first_start == 0.5
    assert scheduled["b"].last_done == pytest.approx(2.5)


def test_page_alignment_and_whole_page_bytes():
    waves = _waves(
        [PrefillChunk(t=0.1, extend_end=8000), PrefillChunk(t=0.4, extend_end=8256)],
        8256,
    )
    assert [wave.tokens for wave in waves] == [7936, 320]
    assert [wave.nbytes for wave in waves] == [7936, 512]


def test_prefill_prefix_hit_travels_with_the_first_wave():
    waves = _waves(
        [PrefillChunk(t=0.1, extend_end=16384), PrefillChunk(t=0.4, extend_end=20480)],
        20480,
    )
    assert [wave.tokens for wave in waves] == [16384, 4096]


def test_bootstrap_gate_merges_early_chunk():
    waves = _waves(
        [PrefillChunk(t=0.1, extend_end=8192), PrefillChunk(t=0.4, extend_end=10240)],
        10240,
        bootstrap_alpha_s=0.28,
    )
    assert [(wave.emit, wave.tokens) for wave in waves] == [(0.4, 10240)]


@pytest.mark.parametrize("chunked_prefill", [True, False])
def test_prefill_finished_before_bootstrap_is_parked(chunked_prefill):
    waves = _waves(
        [PrefillChunk(t=0.10, extend_end=1024)],
        1024,
        bootstrap_alpha_s=0.28,
        chunked_prefill=chunked_prefill,
    )
    assert [(wave.emit, wave.tokens) for wave in waves] == [(0.28, 1024)]


def test_fully_cached_prompt_still_sends_one_wave():
    waves = _waves([PrefillChunk(t=0.4, extend_end=1024)], 1024)
    assert [wave.tokens for wave in waves] == [1024]


def test_disabled_chunking_degrades_to_one_wave():
    waves = _waves(
        [PrefillChunk(t=0.1, extend_end=8192), PrefillChunk(t=0.4, extend_end=10240)],
        10240,
        chunked_prefill=False,
    )
    assert [(wave.emit, wave.tokens) for wave in waves] == [(0.4, 10240)]


@pytest.mark.parametrize("chunked_prefill", [True, False])
def test_prefill_complete_sends_the_whole_prompt_after_prefill(chunked_prefill):
    options = resolve_wave_options(
        {"bootstrap_alpha_s": 0.05, "chunked_prefill": chunked_prefill},
        chunked_prefill_size=8192,
        page_size=256,
        bytes_per_token=1.0,
        decode_allocation_policy="prefill_complete",
    )
    waves = waves_from_chunks(
        [PrefillChunk(t=0.1, extend_end=16384), PrefillChunk(t=0.4, extend_end=20480)],
        req_id="r",
        created_time=0.0,
        input_length=20480,
        options=options,
    )
    # Nothing leaves before prefill ends, not even a prefix hit sent ahead.
    assert [(wave.emit, wave.tokens) for wave in waves] == [
        (pytest.approx(0.45), 20480)
    ]


def test_prefill_start_bootstraps_when_prefill_schedules_the_request():
    def waves(alpha, prefill_start):
        return waves_from_chunks(
            [
                PrefillChunk(t=2.1, extend_end=8192),
                PrefillChunk(t=2.4, extend_end=10240),
            ],
            req_id="r",
            created_time=0.0,
            input_length=10240,
            options=resolve_wave_options(
                {"bootstrap_alpha_s": alpha},
                chunked_prefill_size=8192,
                page_size=256,
                bytes_per_token=1.0,
                decode_allocation_policy="prefill_start",
            ),
            prefill_start=prefill_start,
        )

    # A handshake shorter than the first chunk hides behind it; a longer one
    # merges the first chunk into the next send.
    assert [(w.emit, w.tokens) for w in waves(0.05, 2.0)] == [(2.1, 8192), (2.4, 2048)]
    assert [(w.emit, w.tokens) for w in waves(0.25, 2.0)] == [(2.4, 10240)]
    with pytest.raises(ValueError, match="no prefill start time"):
        waves(0.05, None)


def test_prefill_start_sends_a_cached_prefix_with_the_first_chunk():
    # 256 tokens are cached and known when the batch starts at 0.25 s.
    chunks = [PrefillChunk(0.25, 256), PrefillChunk(1.0, 512), PrefillChunk(2.0, 768)]

    def waves(policy):
        options = resolve_wave_options({}, **LAYOUT, decode_allocation_policy=policy)
        return [
            (wave.emit, wave.tokens)
            for wave in waves_from_chunks(
                chunks,
                req_id="r",
                created_time=0.0,
                input_length=768,
                options=options,
                prefill_start=0.25,
            )
        ]

    assert waves("early") == [(0.25, 256), (1.0, 256), (2.0, 256)]
    # Decode is asked to allocate only once the batch has been scheduled.
    assert waves("prefill_start") == [(1.0, 512), (2.0, 256)]


def test_unknown_allocation_policy_is_rejected():
    with pytest.raises(ValueError, match="decode allocation policy"):
        resolve_wave_options(
            {},
            chunked_prefill_size=8192,
            page_size=256,
            bytes_per_token=1.0,
            decode_allocation_policy="just_in_time",
        )


LAYOUT = {"page_size": 256, "bytes_per_token": 2.0, "chunked_prefill_size": 256}


def _plan(rooms=(0,), decode=1, layouts=(LAYOUT,), **config):
    routes = {f"r{index}": (0, index % decode) for index in range(len(rooms))}
    stats = {
        req_id: {
            "created_time": 0.0,
            "input_length": 512,
            "last_event_time": 1.0,
            "kv_prefill_chunks": [{"t": 1.0, "extend_end": 512}],
        }
        for req_id in routes
    }
    return plan_kv_transfers(
        stats,
        {**routes, "unfinished": (0, 0)},
        list(layouts),
        {"bandwidth_gbps": 1e-6, **config},
        rooms=dict(zip(routes, rooms)),
    )


def test_plan_sizes_waves_from_the_prefill_kv_layout():
    plan = _plan()
    assert plan.transfers["r0"].visible_s == pytest.approx(1.024)
    assert plan.transfers["r0"].wave_tokens == [512]
    assert set(plan.transfers) == {"r0"}
    assert plan.num_queues == 1


def test_plan_without_a_kv_layout_is_an_error():
    with pytest.raises(RuntimeError, match="KV cache layout"):
        _plan(layouts=[None])
    with pytest.raises(ValueError, match="transfer_queues"):
        _plan(transfer_queues=0)


def _two_chunk_stats():
    # 512 tokens in two 256-token chunks; each chunk's 512 bytes take 0.512 s.
    return {
        "r0": {
            "created_time": 0.0,
            "queue_end": 0.25,
            "input_length": 512,
            "last_event_time": 1.0,
            "kv_prefill_chunks": [
                {"t": 0.5, "extend_end": 256},
                {"t": 1.0, "extend_end": 512},
            ],
        }
    }


@pytest.mark.parametrize(
    ("policy", "wave_tokens", "visible"),
    [
        # The first chunk's send hides behind the second chunk's compute.
        ("early", [256, 256], 0.524),
        ("prefill_start", [256, 256], 0.524),
        # The whole prompt is sent after prefill, so none of it is hidden.
        ("prefill_complete", [512], 1.024),
    ],
)
def test_prefill_complete_gives_up_the_overlap_with_chunked_prefill(
    policy, wave_tokens, visible
):
    plan = plan_kv_transfers(
        _two_chunk_stats(),
        {"r0": (0, 0)},
        [LAYOUT],
        {"bandwidth_gbps": 1e-6},
        rooms={"r0": 0},
        decode_allocation_policy=policy,
    )
    transfer = plan.transfers["r0"]
    assert transfer.wave_tokens == wave_tokens
    assert transfer.visible_s == pytest.approx(visible)
    assert transfer.send_s == pytest.approx(1.024)


def _decode_inputs(monkeypatch, policy, reservation, kv_config, stats=None):
    """Annotate and rebase one request as the runner does between the passes."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    config = pd_bench_runner.ConfigManager
    monkeypatch.setattr(config, "get_kv_transfer_config", lambda: kv_config)
    monkeypatch.setattr(
        config,
        "get_accelerator_info",
        lambda: SimpleNamespace(inter_node_bandwidth_gb=None),
    )
    runner = object.__new__(pd_bench_runner.PDDisaggBenchmarkRunner)
    runner.decode_allocation_policy = policy
    runner.model_decode_reservation = reservation
    runner.prefill_stats = _two_chunk_stats() if stats is None else stats
    runner.routes = {"r0": (0, 0)}
    runner.transfers = {}
    req = GenericRequest(
        token_ids=[1] * 512,
        input_length=512,
        output_length=2,
        extra_args={"rid": "r0", "bootstrap_room": 0},
        custom_params={"created_time": 0.0},
    )
    dataset = SimpleDataset(reqs=[req])
    runner.annotate_kv_transfers(dataset, [LAYOUT])
    ready, missing = runner.carry_prefill_end_to_decode(dataset)
    assert (len(ready), missing) == (1, [])
    # The scheduler receives these inside custom_params, which SGLang validates.
    from sglang.srt.sampling.sampling_params import validate_custom_params

    validate_custom_params({"simulation": req.custom_params})
    return req.custom_params


# Arrival 0, prefill from 0.25 to 1.0. Chunked sends leave 0.524 s visible after
# prefill; the whole prompt takes 1.024 s.
@pytest.mark.parametrize(
    ("policy", "reservation", "created", "visible", "steps", "after_alloc"),
    [
        ("early", False, 1.0, 0.524, None, None),
        ("prefill_complete", False, 1.0, 1.024, None, 1.024),
        # Prefill waits for the allocation: 0.75 s of compute, then the tail.
        ("early", True, 0.0, 1.524, None, 1.274),
        # Prefill runs on. Past the first chunk, the whole prompt leaves at its end.
        ("prefill_start", True, 0.25, 1.274, [(0.25, 1.274), (0.75, 1.774)], 1.024),
        ("prefill_complete", True, 1.0, 1.024, None, 1.024),
    ],
)
def test_decode_starts_when_the_policy_lets_it_reserve_kv(
    monkeypatch, policy, reservation, created, visible, steps, after_alloc
):
    params = _decode_inputs(monkeypatch, policy, reservation, {"bandwidth_gbps": 1e-6})
    assert params["created_time"] == created
    assert params["kv_xfer_visible_s"] == pytest.approx(visible)
    if steps is None:
        assert "kv_xfer_late_steps" not in params
    else:
        assert json.loads(params["kv_xfer_late_steps"]) == [
            pytest.approx(list(step)) for step in steps
        ]
    if after_alloc is None:
        assert "kv_xfer_after_alloc_s" not in params
    else:
        assert params["kv_xfer_after_alloc_s"] == pytest.approx(after_alloc)


def test_reservation_scales_only_the_transfer_waits(monkeypatch):
    config = {"bandwidth_gbps": 1e-6, "visible_scale": 0.5, "bootstrap_alpha_s": 0.1}
    start = _decode_inputs(monkeypatch, "prefill_start", True, config)
    assert start["kv_xfer_visible_s"] == pytest.approx(0.75 + 0.5 * 0.524)
    assert json.loads(start["kv_xfer_late_steps"]) == [
        pytest.approx([0.15, 0.75 + 0.5 * 0.524]),
        pytest.approx([0.65, 0.75 + 0.5 * 1.024]),
    ]
    assert start["kv_xfer_after_alloc_s"] == pytest.approx(0.5 * (0.1 + 1.024))
    early = _decode_inputs(monkeypatch, "early", True, config)
    assert early["kv_xfer_visible_s"] == pytest.approx(1.0 + 0.5 * 0.524)
    assert early["kv_xfer_after_alloc_s"] == pytest.approx(0.75 + 0.5 * 0.524)


@pytest.mark.parametrize(
    ("policy", "created", "visible", "after_alloc"),
    [("early", 0.0, 1.0, 0.75), ("prefill_start", 0.25, 0.75, None)],
)
def test_reservation_waits_for_prefill_without_a_transfer_model(
    monkeypatch, policy, created, visible, after_alloc
):
    params = _decode_inputs(monkeypatch, policy, True, {})
    assert params["created_time"] == created
    assert params["kv_xfer_visible_s"] == pytest.approx(visible)
    assert params.get("kv_xfer_after_alloc_s") == after_alloc


@pytest.mark.parametrize("policy", ["early", "prefill_start", "prefill_complete"])
def test_an_allocation_on_time_never_delays_the_plan(monkeypatch, policy):
    rng = random.Random(0)
    for _ in range(200):
        start = rng.uniform(0, 2)
        first = start + rng.uniform(0.01, 1)
        end = first + rng.uniform(0.01, 1)
        stats = {
            "r0": {
                "created_time": 0.0,
                "queue_end": start,
                "input_length": 512,
                "last_event_time": end,
                "kv_prefill_chunks": [
                    # A cached prefix may leave before the first forward.
                    *([{"t": start, "extend_end": 256}] if rng.random() < 0.5 else []),
                    {"t": first, "extend_end": 256 if rng.random() < 0.5 else 384},
                    {"t": end, "extend_end": 512},
                ],
            }
        }
        config = {
            "bandwidth_gbps": 10 ** rng.uniform(-7, -4),
            "alpha_us": rng.choice([0, 1000]),
            "bootstrap_alpha_s": rng.choice([0.0, rng.uniform(0, 2)]),
            "visible_scale": rng.choice([0.0, 0.3, 1.0]),
            "chunked_prefill": rng.random() < 0.8,
        }
        params = _decode_inputs(monkeypatch, policy, True, config, stats)
        # An idle decode wakes 1 us after the arrival it jumps to.
        for waited in (0.0, 1e-6):
            late = _arrival(params, waited) - params["kv_xfer_visible_s"]
            assert late <= waited + 1e-9, (policy, stats, config)


def _arrival(params, waited):
    """Decode's gate: the arrival if Decode allocates ``waited`` s after its start."""
    for latest, arrival in json.loads(params.get("kv_xfer_late_steps", "[]")):
        if waited <= latest:
            return arrival
    return waited + params.get("kv_xfer_after_alloc_s", 0.0)


def test_late_prefill_start_allocations_match_a_replay(monkeypatch):
    """Allocating late gives the arrival that a plan bootstrapped then would give."""
    rng = random.Random(1)
    moved = 0
    for _ in range(200):
        chunks, t = [], rng.uniform(0, 1)
        start = t
        for index in range(rng.randint(1, 5)):
            t += rng.uniform(0.01, 0.5)
            chunks.append({"t": t, "extend_end": 256 * (index + 1)})
        stat = {
            "created_time": 0.0,
            "queue_end": start,
            "input_length": 256 * len(chunks),
            "last_event_time": t,
            "kv_prefill_chunks": chunks,
        }
        config = {
            "bandwidth_gbps": 10 ** rng.uniform(-6.5, -5),
            "alpha_us": 1000,
            "bootstrap_alpha_s": rng.choice([0.0, 0.1]),
        }
        params = _decode_inputs(
            monkeypatch, "prefill_start", True, config, {"r0": stat}
        )
        waited = rng.uniform(0, 1.5 * (t - start))
        # The same prefill, had it first been scheduled when Decode allocated.
        replay = {"r0": {**stat, "queue_end": start + waited}}
        late = _decode_inputs(monkeypatch, "prefill_start", True, config, replay)
        if start + waited <= t:
            expected = waited + late["kv_xfer_visible_s"]
        else:
            send = 0.001 + 512 * len(chunks) / (config["bandwidth_gbps"] * 1e9)
            expected = waited + config["bootstrap_alpha_s"] + send
        assert _arrival(params, waited) == pytest.approx(expected)
        moved += expected > params["kv_xfer_visible_s"] + 1e-6
    assert moved > 50


def test_late_allocation_keeps_the_delay_other_transfers_added():
    chunks = [PrefillChunk(0.5, 256), PrefillChunk(1.0, 512)]
    options = resolve_wave_options(
        {}, **LAYOUT, decode_allocation_policy="prefill_start"
    )
    estimator = KVTransferEstimator({"bandwidth_gbps": 1e-6})
    waves = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=512,
        options=options,
        prefill_start=0.25,
    )
    item = RequestWaves("r", waves, prefill_end=1.0)
    planned = schedule_transfers({0: [item]}, estimator)["r"]
    for delay in (0.0, 2.0):
        late = late_bootstrap(
            chunks,
            replace(planned, last_done=planned.last_done + delay),
            estimator,
            prefill_start=0.25,
            input_length=512,
            options=options,
        )
        assert late.steps == [
            pytest.approx((0.5, 1.524 + delay)),
            pytest.approx((1.0, 2.024 + delay)),
        ]
        assert late.after_s == pytest.approx(1.024 + delay)


def test_prefill_start_needs_the_reservation_model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    factory = Mock()
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)

    def args(policy, **fields):
        return SimpleNamespace(disaggregation_decode_allocation_policy=policy, **fields)

    def run(policy, reservation, **prefill):
        return pd_bench_runner.PDDisaggBenchmarkRunner(
            [args(policy, **prefill)],
            [args(policy)],
            router=object(),
            model_decode_reservation=reservation,
        )

    with pytest.raises(ValueError, match="model_decode_reservation=True"):
        run("prefill_start", False)
    with pytest.raises(ValueError, match="optimistic prefill"):
        run("early", True, optimistic_prefill_attempts=1)
    factory.assert_not_called()

    runner = run("prefill_start", True)
    assert runner.decode_allocation_policy == "prefill_start"
    # SGLang validates prefill as a deferred policy it knows; decode is fake.
    assert [
        call.args[0].disaggregation_decode_allocation_policy
        for call in factory.call_args_list
    ] == ["prefill_complete", "early"]


@pytest.mark.parametrize(
    ("decode_args", "message"),
    [
        ({"attn_cp_size": 2}, "attention context parallelism"),
        ({"pp_size": 2}, "decode pipeline parallelism"),
        ({"decoupled_spec_role": "draft"}, "decoupled speculation"),
        ({"enable_pd_role_switch": True}, "runtime PD role switching"),
        ({"language_only": True}, "encoder disaggregation"),
        ({"enable_hisparse": True}, "HiSparse"),
        ({"disaggregation_decode_host_receive_threshold": 0.5}, "host KV buffering"),
        ({"disaggregation_decode_enable_radix_cache": True}, "decode radix cache"),
        ({"enable_hierarchical_cache": True}, "decode HiCache"),
    ],
)
@pytest.mark.parametrize("policy_name", ["prefill_start", "prefill_complete"])
def test_deferred_policies_reject_what_sglang_rejects_on_decode(
    monkeypatch, decode_args, message, policy_name
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    factory = Mock()
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)
    policy = {"disaggregation_decode_allocation_policy": policy_name}
    with pytest.raises(ValueError, match=f"{policy_name} does not yet.*{message}"):
        pd_bench_runner.PDDisaggBenchmarkRunner(
            [SimpleNamespace(**policy)],
            [SimpleNamespace(**policy, **decode_args)],
            router=object(),
            model_decode_reservation=True,
        )
    factory.assert_not_called()


@pytest.mark.parametrize("mode", ["OFFLINE", "BLOCKING"])
def test_simulated_decode_refuses_to_defer_outside_the_pd_runner(monkeypatch, mode):
    from sglang_simulator.compat import apply_simulator_server_args

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", mode)
    prefill = {
        "disaggregation_mode": "prefill",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_decode_allocation_policy": "prefill_complete",
    }
    decode = {**prefill, "disaggregation_mode": "decode"}
    # Prefill keeps what SGLang validates.
    apply_simulator_server_args(prefill)
    assert prefill["disaggregation_decode_allocation_policy"] == "prefill_complete"
    assert prefill["disaggregation_transfer_backend"] == "mooncake"
    # Decode on the fake transport would otherwise silently run as `early`.
    with pytest.raises(ValueError, match="cannot defer KV allocation"):
        apply_simulator_server_args(decode)


@pytest.mark.parametrize("namespace", [False, True])
def test_pd_runner_launches_deferred_decode_instances_as_early(monkeypatch, namespace):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from msgspec.structs import asdict
    from sglang_simulator.compat import apply_simulator_server_args

    from benchmark.simulator import pd_bench_runner
    from sglang.srt.server_args import ServerArgs

    factory = Mock()
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)
    make = SimpleNamespace if namespace else ServerArgs
    common = {
        "model_path": "unused",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_decode_allocation_policy": "prefill_complete",
    }
    prefill = make(disaggregation_mode="prefill", **common)
    decode = make(disaggregation_mode="decode", **common)
    runner = pd_bench_runner.PDDisaggBenchmarkRunner(
        [prefill], [decode], router=object()
    )
    assert runner.decode_allocation_policy == "prefill_complete"
    launched = [call.args[0] for call in factory.call_args_list]
    assert launched[0] is prefill
    assert launched[1].disaggregation_decode_allocation_policy == "early"
    assert launched[1].disaggregation_mode == "decode"
    # The caller's arguments are left as given.
    assert decode.disaggregation_decode_allocation_policy == "prefill_complete"
    if not namespace:
        # The decode copy passes the simulator's own launch-time check.
        fields = asdict(launched[1])
        apply_simulator_server_args(fields)
        assert fields["disaggregation_transfer_backend"] == "fake"


@pytest.mark.parametrize(
    ("state_types", "rejected"), [([], False), (["dsa"], False), (["mamba"], True)]
)
def test_offline_prefill_complete_supports_full_attention_and_dsa_pools(
    transport_modules, state_types, rejected
):
    utils, *_ = transport_modules
    disaggregation.install_transport_hooks()
    manager_class = utils.get_kv_class("mooncake", "manager")
    args = SimpleNamespace(state_types=state_types)
    server_args = SimpleNamespace(
        disaggregation_decode_allocation_policy="prefill_complete"
    )
    if rejected:
        with pytest.raises(ValueError, match="full-attention and DSA"):
            manager_class(args, "prefill", server_args)
    else:
        assert manager_class(args, "prefill", server_args).kv_args is args


def test_pd_instances_share_one_allocation_policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator import pd_bench_runner

    factory = Mock()
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)
    runner_class = pd_bench_runner.PDDisaggBenchmarkRunner

    def args(policy):
        return SimpleNamespace(disaggregation_decode_allocation_policy=policy)

    with pytest.raises(ValueError, match="same disaggregation_decode_allocation"):
        runner_class([args("early")], [args("prefill_complete")], router=object())
    with pytest.raises(ValueError, match="does not model"):
        runner_class([args("just_in_time")], [args("just_in_time")], router=object())
    factory.assert_not_called()
    runner = runner_class(
        [args("prefill_complete")], [args("prefill_complete")], router=object()
    )
    assert runner.decode_allocation_policy == "prefill_complete"
    # Arguments without the field keep SGLang's default.
    default = runner_class([object()], [object()], router=object())
    assert default.decode_allocation_policy == "early"


@pytest.fixture
def offline_dispatcher(monkeypatch):
    from sglang_simulator.simulation.sglang import scheduler
    from sglang_simulator.simulation.types import SimulationMode

    class TokenizedGenerateReqInput:
        def __init__(self, rid, created_time, total):
            simulation = {"total_request": total, "created_time": created_time}
            self.rid = rid
            self.sampling_params = SimpleNamespace(
                custom_params={"simulation": simulation}
            )

    monkeypatch.setattr(scheduler.ReqDispatcher, "_instance", None)
    monkeypatch.setattr(scheduler.ReqDispatcher, "_initialized", False)
    dispatcher = scheduler.ReqDispatcher(SimulationMode.OFFLINE)

    def add(arrivals, total):
        dispatcher.add(
            [TokenizedGenerateReqInput(rid, at, total) for rid, at in arrivals]
        )

    return dispatcher, add


def test_simultaneous_arrivals_keep_their_receive_order(
    monkeypatch, offline_dispatcher
):
    from sglang_simulator.simulation.sglang import scheduler

    # A coarse clock returns the same tick for requests received back to back.
    monkeypatch.setattr(scheduler.time, "time_ns", lambda: 0)
    dispatcher, add = offline_dispatcher
    add([("c", 1.0), ("a", 0.0), ("b", 0.0), ("d", 1.0)], total=4)
    queue = dispatcher.future_queue
    order = [scheduler.heapq.heappop(queue)[2].rid for _ in range(4)]
    assert order == ["a", "b", "c", "d"]


def test_no_arrival_is_next_until_every_request_is_received(offline_dispatcher):
    dispatcher, add = offline_dispatcher
    add([("late", 5.0), ("later", 6.0)], total=3)
    # An idle scheduler would move its clock to 5 s and replay "first" late.
    assert not dispatcher.has_next()
    assert dispatcher.dispatch() == []
    add([("first", 1.0)], total=3)
    assert dispatcher.has_next()
    assert dispatcher.next_req_from_future_ts() == 1.0


def test_decode_requests_forward_the_transfer_waits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner

    runner = object.__new__(SGLangBenchmarkRunner)
    req = GenericRequest(
        token_ids=[1],
        input_length=1,
        output_length=1,
        custom_params={
            "created_time": 2.0,
            "kv_xfer_visible_s": 0.5,
            "kv_xfer_late_steps": "[[0.1, 0.6]]",
            "kv_xfer_after_alloc_s": 0.25,
        },
    )
    [(_, params)] = list(runner.get_request(SimpleDataset(reqs=[req])))
    assert params == {
        "total_request": 1,
        "created_time": 2.0,
        "kv_xfer_visible_s": 0.5,
        "kv_xfer_late_steps": "[[0.1, 0.6]]",
        "kv_xfer_after_alloc_s": 0.25,
    }


# With four queues, rooms 0 and 1 land on queues 3 and 1; rooms 1 and 3 share queue 1.
@pytest.mark.parametrize(
    ("rooms", "decode", "transfer_queues", "num_queues", "waits"),
    [
        ((0, 1), 1, 4, 2, [2.048, 2.048]),
        ((0, 1), 1, 1, 1, [1.024, 2.048]),
        ((1, 3), 2, 4, 1, [1.024, 2.048]),
    ],
)
def test_requests_share_the_prefill_node_or_their_room_queue(
    rooms, decode, transfer_queues, num_queues, waits
):
    plan = _plan(rooms, decode, max_inflight_waves=1, transfer_queues=transfer_queues)
    assert plan.num_queues == num_queues
    assert [plan.transfers[f"r{i}"].visible_s for i in range(2)] == pytest.approx(waits)


def test_room_transfer_queue_matches_mooncake():
    from sglang.srt.disaggregation.mooncake.conn import _mix_room_id

    # Rooms of one DP shard share their low bits; 2**63 - 1 is the largest room.
    rooms = [0, 1, 3, 2**63 - 1, *range(100, 228, 4)]
    for queues in (1, 3, 4):
        assert [room_transfer_queue(room, queues) for room in rooms] == [
            _mix_room_id(room) % queues for room in rooms
        ]


def test_example_network_profiles_load_from_file(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(PROFILES), encoding="utf-8")
    profiles = load_network_profiles(str(path))
    assert profiles
    for name, profile in profiles.items():
        assert profile["alpha_us"] > 0
        assert profile["bandwidth_gbps"] > 0
        estimator = KVTransferEstimator(
            {"network": name, "network_profiles": str(path)}
        )
        assert estimator.est_service_dur(0) == pytest.approx(profile["alpha_us"] * 1e-6)
        assert estimator.est_excursion(32_000_000, req_id="r", wave_index=0) >= 0


def test_network_profiles_must_map_names_to_profiles():
    assert load_network_profiles(None) == {}
    with pytest.raises(ValueError, match="network_profiles"):
        load_network_profiles({"RDMA": 1.0})


def test_excursion_is_reproducible_per_request():
    first = KVTransferEstimator(_network("RDMA", seed=7))
    second = KVTransferEstimator(_network("RDMA", seed=7))
    second.est_excursion(32_000_000, req_id="other", wave_index=0)
    assert _draws(first) == _draws(second)


def test_configured_bandwidth_wins_over_the_accelerator():
    fitted = KVTransferEstimator(_network("RDMA"), accelerator_bandwidth=1)
    assert fitted.bandwidth == PROFILES["RDMA"]["bandwidth_gbps"] * 1e9
    nominal = KVTransferEstimator({}, accelerator_bandwidth=5e9)
    assert nominal.est_service_dur(5_000_000_000) == 1.0
    with pytest.raises(ValueError, match="bandwidth_gbps"):
        KVTransferEstimator({})


def test_unknown_network_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        KVTransferEstimator(_network("NOT_A_NETWORK"))
    with pytest.raises(ValueError, match="network_profiles"):
        KVTransferEstimator({"network": "RDMA"})


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"alpha_us": -1, "bandwidth_gbps": 1}, "alpha_us"),
        ({"alpha_us": 1, "bandwidth_gbps": 0}, "bandwidth"),
        (
            {
                "alpha_us": 1,
                "bandwidth_gbps": 1,
                "excursion": {"bands": [{"probability": 2, "magnitude_s": {0.1: 1}}]},
            },
            "probability",
        ),
    ],
)
def test_invalid_estimator_parameters_are_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        KVTransferEstimator(config)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_kv_profile_values_are_rejected_at_input(value):
    for field in ("alpha_us", "bandwidth_gbps"):
        config = {"bandwidth_gbps": 1, field: value}
        with pytest.raises(ValueError, match=field.removesuffix("_gbps")):
            KVTransferEstimator(config)
    with pytest.raises(ValueError, match="bandwidth"):
        KVTransferEstimator({}, accelerator_bandwidth=value)
    with pytest.raises(ValueError, match="bootstrap_alpha_s"):
        _options(bootstrap_alpha_s=value)

    band = {"probability": 1, "magnitude_s": {0.1: 1}}
    for field, bad in (
        ("probability", value),
        ("magnitude_s", {value: 1}),
        ("magnitude_s", {0.1: value}),
    ):
        with pytest.raises(ValueError, match=field):
            KVTransferEstimator(
                {"bandwidth_gbps": 1, "excursion": {"bands": [{**band, field: bad}]}}
            )
    with pytest.raises(ValueError, match="later_wave_exc_scale"):
        KVTransferEstimator(
            {
                "bandwidth_gbps": 1,
                "excursion": {"bands": [band], "later_wave_exc_scale": value},
            }
        )


def test_excursion_band_allows_an_open_upper_bound_not_nan():
    def estimator(**band):
        return KVTransferEstimator(
            {
                "bandwidth_gbps": 1,
                "excursion": {
                    "bands": [
                        {"probability": 1, "magnitude_s": {0.125: 1}, **band},
                    ]
                },
            }
        )

    assert estimator().est_excursion(1, "r", 0) == 0.125
    assert estimator(max_bytes=float("inf")).est_excursion(1, "r", 0) == 0.125
    with pytest.raises(ValueError, match="max_bytes"):
        estimator(max_bytes=float("nan"))
    with pytest.raises(ValueError, match="magnitude_s"):
        estimator(magnitude_s={0.1: 1e308, 0.2: 1e308})
