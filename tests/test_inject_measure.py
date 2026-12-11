"""AP-10: the harness for the prefill cost of ``drop`` against ``keep`` (``eval/inject/cache_cost.py``), tested against simulations.

These tests prove that the harness works. They say nothing about a real engine: the measurement on a real engine is
open (``docs/injektion-cachekosten.md``).
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from eval.inject.cache_cost import ARMS, Measurement, main, summarize
from eval.inject.sim_engine import BLOCK, PrefixCache, SimEngine, render_tokens


def test_the_simulated_prefix_cache_counts_whole_blocks_of_the_common_prefix():
    cache = PrefixCache()
    words = [f"w{i}" for i in range(100)]
    assert cache.lookup_and_store(words) == 0
    assert cache.lookup_and_store(words + ["x"]) == 96  # 100 shared words, whole blocks of 16
    assert cache.lookup_and_store(words[:40] + ["other"] * 30) == 32
    assert cache.lookup_and_store(["z"] * 20) == 0
    assert BLOCK == 16


def test_the_simulated_engine_reports_cached_tokens_like_vllm_and_never_limits_anything():
    with SimEngine() as engine:
        body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "wort " * 60}]}).encode()
        first = httpx.post(engine.url + "/v1/chat/completions", content=body, timeout=10)
        second = httpx.post(engine.url + "/v1/chat/completions", content=body, timeout=10)
    usage = [json.loads(line[5:])["usage"] for line in second.text.splitlines() if line.startswith("data:") and '"usage"' in line and "[DONE]" not in line][-1]
    assert usage["prompt_tokens"] == len(render_tokens([{"role": "user", "content": "wort " * 60}]))
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] // BLOCK * BLOCK
    assert first.status_code == 200 and "max_tokens" not in first.text


def test_a_dry_run_produces_results_and_labels_itself_as_a_simulation(tmp_path: Path, capsys):
    out = tmp_path / "run"
    assert main(["--simulate", "--turns", "6", "--steps", "3", "--repeat", "1", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert summary["engine"] == "simulated-prefix-cache"
    assert set(summary["arms"]) == set(ARMS) and all(summary["arms"][a]["errors"] == 0 for a in ARMS)
    assert len(rows) == 3 * 6 * 4  # arms x turns x (steps + 1)
    # the injecting arms got blocks, the baseline none
    assert summary["arms"]["none"]["requests_with_block"] == 0
    assert summary["arms"]["drop"]["requests_with_block"] > 0 and summary["arms"]["keep"]["requests_with_block"] > 0
    # keep sends the longer context (the old blocks stay), and drop recomputes more of it: the effect J-6 asks about
    assert summary["drop_vs_keep"]["context_growth_keep_vs_drop_tokens"] > 0
    assert summary["drop_vs_keep"]["prefill_extra_tokens"] > 0
    assert all(r["cached_tokens"] is not None for r in rows)
    assert (out / "private").is_dir() and "tmp" not in str(out.relative_to(tmp_path)).split("/")


def row(arm, step, prompt, cached, ttft=0.1, error=None, block=False, turn=0):
    return Measurement(arm, 0, turn, step, prompt, cached, ttft, ttft + 0.1, block, error)


def test_the_summary_adds_up_prefill_and_compares_the_arms():
    rows = [
        row("none", 0, 100, 0), row("none", 1, 110, 100),
        row("drop", 0, 150, 0, block=True), row("drop", 1, 160, 100),
        row("keep", 0, 150, 0, block=True), row("keep", 1, 160, 150),
    ]
    summary = summarize(rows, engine="e")
    assert summary["arms"]["none"]["prefill_tokens"] == 110
    assert summary["arms"]["drop"]["prefill_tokens"] == 210 and summary["arms"]["keep"]["prefill_tokens"] == 160
    assert summary["drop_vs_keep"] == {"prefill_extra_tokens": 50, "prefill_extra_ratio": 0.3125, "context_growth_keep_vs_drop_tokens": 0}
    assert summary["against_no_injection"] == {"drop": 0.9091, "keep": 0.4545}
    assert "note" not in summary


def test_an_engine_that_does_not_report_cached_tokens_is_called_out_and_errors_are_kept_apart():
    rows = [row("none", 0, 100, None), row("drop", 0, 150, None), row("drop", 1, None, None, error="http-502"), row("keep", 0, 150, None)]
    summary = summarize(rows, engine="e")
    assert "cached_tokens" in summary["note"] and "drop_vs_keep" not in summary
    assert summary["arms"]["drop"]["errors"] == 1 and summary["arms"]["drop"]["requests"] == 1


def test_the_eval_ports_are_refused():
    with pytest.raises(SystemExit):
        main(["--engine-url", "http://127.0.0.1:18102", "--knowledge-url", "http://127.0.0.1:9", "--topics-file", "x.jsonl"])


def test_the_harness_sets_no_token_cap_and_no_read_timeout():
    source = (Path(__file__).resolve().parent.parent / "eval" / "inject" / "cache_cost.py").read_text()
    assert "max_tokens" not in source.replace("no ``max_tokens``", "").replace("max_tokens, no", "")
    assert "httpx.Timeout(None, connect=10.0)" in source
