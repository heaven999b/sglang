# Tuning harness for agent workloads

A small reference harness that searches prefill/decode serving settings in the
OFFLINE simulator and promotes a winner only if paired real-hardware runs confirm
it. It uses the public PD benchmark (`PDDisaggBenchmarkRunner`) and nothing else.

With SGLang and the simulator [installed](../../README.md), run from the checkout:

```bash
cd /path/to/sglang
export PYTHONPATH=$PWD/tools/sglang-simulator/examples${PYTHONPATH:+:$PYTHONPATH}
export SGLANG_USE_CPU_ENGINE=1
python3 -m tuning_harness search \
  --config tools/sglang-simulator/examples/tuning_harness/configs/agent_pd.json \
  --out /tmp/tuning
```

The example needs no GPU. Its step times come from the `linear` predictor and
are **illustrative, not calibrated**: use it to see the workflow, not to choose a
policy. Point `sim_config` at a calibrated predictor before trusting a ranking.

## What it does

1. **Workload.** Multi-turn sessions: shared project prefixes, growing contexts,
   and a tool call between turns. Generate them from lognormal lengths and
   latencies, or replay your own with `"workload": {"trace": "sessions.jsonl"}`.
   A trace holds lengths and timings only, one session per line:

   ```json
   {"session_id": "a", "arrival_s": 0.0, "project": 0, "shared_prefix_tokens": 2048, "turns": [{"prompt_tokens": 300, "output_tokens": 80, "tool_s": 1.2}, {"prompt_tokens": 900, "output_tokens": 40}]}
   ```

2. **Candidates.** `space` lists values for `decode_allocation_policy`,
   `chunked_prefill_size`, `pd_ratio` and `router`. `search` is `{"method": "grid"}`
   (default) or `{"method": "random", "samples": 8, "seed": 0}`.
3. **Simulation.** Each candidate runs in its own process with
   `model_decode_reservation=True`, so every allocation policy pays for the decode
   KV it reserves.
4. **Report.** Candidates are ranked by goodput per GPU: requests that meet both
   `slo.ttft_s` and `slo.tpot_s`, per second and GPU. `report.md` also marks the
   Pareto front over goodput, p90 TTFT and p90 TPOT.
5. **Ledger.** `ledger.jsonl` gets one record per run: candidate, hashes of the
   workload, simulator config, predictor files and model config, the SGLang commit
   with a hash of local changes, replay convergence and metrics. Candidates run this
   checkout even if another SGLang is installed. A rerun reuses finished records
   whose inputs and code are unchanged.

`search` exits with 1 if any candidate failed or did not converge. Those are
listed under the table and never ranked. Logs are in `logs/`.

### Closed-loop replay

A turn arrives one tool call after the previous turn *finished*, so a slower
configuration also receives its later turns later. The OFFLINE simulator replays
fixed timestamps, so the harness reruns it with arrivals recomputed from the last
run's completions until they stop changing. A completion depends only on earlier
arrivals: each rerun makes a longer prefix of the timeline exact, and the result
is the closed loop, not an approximation of it. This needs runs that repeat
exactly, hence the required `scheduler.ignore_cpu_overhead`. Dense workloads need
more reruns; `max_rounds` (default 100) bounds them.

## Gate

Run baseline (A) and candidate (B) on real GPUs back to back, alternating the
order, and write down one number per run: any metric that `search` records in the
ledger. The harness does not launch servers.

```json
{
  "metric": "goodput_per_gpu",
  "higher_is_better": true,
  "min_gain": 0.02,
  "baseline": {"decode_allocation_policy": "early", "chunked_prefill_size": 4096},
  "candidate": {"decode_allocation_policy": "prefill_start", "chunked_prefill_size": 4096},
  "pairs": [
    {"order": "AB", "baseline": 1.00, "candidate": 1.06},
    {"order": "BA", "baseline": 1.01, "candidate": 1.05}
  ]
}
```

```bash
python3 -m tuning_harness gate --measurements pairs.json --ledger /tmp/tuning/ledger.jsonl
```

The gate promotes (exit code 0) only if an exact sign-flip test over the pairs
puts the gain above `min_gain` at level `alpha` (default 0.05). That takes at
least five pairs, with AB and BA balanced so that drift cancels; otherwise the
verdict is `inconclusive`. Fix the number of pairs before measuring: adding pairs
until the gate passes defeats the test. With `--ledger` it also records how far the
simulated values and the simulated change were from the measured ones.

## Limits

- Everything the [PD benchmark](../../README.md) does not model is missing here
  too: prefill is not replanned after a late decode allocation, and prefill does
  not keep KV while it waits for decode.
- Output lengths are fixed by the workload, and generated tokens are synthetic. A
  turn's prompt contains the previous output, which prefill has not cached.
- `router` applies the same policy to prefill and decode. The benchmark has no
  prefix-aware routing yet, so with several prefill instances a session loses its
  cache whenever a turn lands elsewhere.
