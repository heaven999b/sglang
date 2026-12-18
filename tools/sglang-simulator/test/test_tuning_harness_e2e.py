"""One real harness search: worker processes, closed-loop replay and ledger."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pd_e2e

SGLANG_ROOT = Path(__file__).parents[3]
EXAMPLES = Path(__file__).parents[1] / "examples"
CONFIGS = EXAMPLES / "tuning_harness" / "configs"


def _search(config, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    paths = [str(SGLANG_ROOT), str(EXAMPLES), os.environ.get("PYTHONPATH")]
    result = subprocess.run(
        [sys.executable, "-m", "tuning_harness", "search"]
        + ["--config", str(path), "--out", str(tmp_path / "out")],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)},
        capture_output=True,
        text=True,
        timeout=900,
    )
    ledger = tmp_path / "out" / "ledger.jsonl"
    return result, [json.loads(line) for line in ledger.read_text().splitlines()]


def test_search_converges_repeats_and_survives_a_crash(tmp_path):
    config = json.loads((CONFIGS / "agent_pd.json").read_text())
    config["model_path"] = str((CONFIGS / config["model_path"]).resolve())
    config["sim_config"] = str(CONFIGS / config["sim_config"])
    config["workload"].update(sessions=4, max_turns=3)
    config["space"] = {
        "decode_allocation_policy": ["early", "prefill_start"],
        "chunked_prefill_size": [1024],
    }
    result, records = _search(config, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [record["status"] for record in records] == ["ok", "ok"]
    for record in records:
        assert record["replay"]["converged"] and record["replay"]["rounds"] > 1
        assert record["metrics"]["requests"] > 4
        assert record["metrics"]["prefix_cache_hit"] > 0
    # Reserving from prefill start leaves less decode KV idle than from arrival.
    early, start = (record["metrics"]["decode_kv_idle_token_s"] for record in records)
    assert early > start > 0

    # A new process reproduces the numbers exactly.
    (tmp_path / "again").mkdir()
    _, again = _search(config, tmp_path / "again")
    assert [r["metrics"] for r in again] == [r["metrics"] for r in records]

    # SGLang kills its process tree when it cannot start; the search goes on.
    (tmp_path / "crash").mkdir()
    config["decode_server_args"]["max_total_tokens"] = 1
    config["space"]["decode_allocation_policy"] = ["early"]
    result, records = _search(config, tmp_path / "crash")
    assert result.returncode == 1
    assert [record["status"] for record in records] == ["failed"]
    assert "Not ranked" in result.stdout
