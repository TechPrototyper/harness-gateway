"""AP-20: the runner against stubs. Real model runs are not part of this test (they are pending, see docs/eval-harness.md)."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

from eval import run_arm
from tests.eval_support import Fault, answering, base_args, rows_of, run, write_bench
from tests.stubs.eval_engine import EvalEngine

K_APPLIED = "route=pinned; protocol=off; inject=2 (skip-redundant=1); toolguard=off; jsonguard=off"


def engine_for(tmp: Path, **kw):
    write_bench(tmp / "bench")
    applied = kw.pop("applied", None)
    on_request = kw.pop("on_request", None)
    return EvalEngine(answering(tmp / "bench", **kw), applied=applied, on_request=on_request).start()


def test_arm_n_direct_scores_items_writes_each_row_and_sends_no_limit_and_no_gateway_header(tmp_path):
    engine = engine_for(tmp_path, wrong={"question 2", "question 4"})
    try:
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        rows = rows_of(tmp_path, "r1", "N", "gpqa")
        assert len(rows) == 6
        assert sorted(r["correct"] for r in rows).count(False) == 2
        assert all(r["outcome"] == "ok" and r["finish"] == "stop" and r["tokens"] > 0 for r in rows)
        assert len({r["rid"] for r in rows}) == 6 and all(r["rid_echoed"] for r in rows)
        for request in engine.requests:
            body = request.json
            assert "max_tokens" not in json.dumps(body) and body["temperature"] == 0.0 and body["stream"] is True
            assert not [h for h in request.headers if h.startswith("x-gateway") or h == "x-inference-client-id"]
            assert request.headers["authorization"] == "Bearer test-key-not-a-secret"
        complete = (tmp_path / "results" / "r1" / "N" / "gpqa.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in complete] == [str(i) for i in range(6)]
        manifest = json.loads((tmp_path / "results" / "r1" / "N" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["arm"] == "N" and manifest["model"] == "test-model" and "key" not in json.dumps(manifest)
    finally:
        engine.stop()


def test_bypass_arm_sends_the_headers_and_a_session_per_item(tmp_path):
    engine = engine_for(tmp_path, applied="bypass=all")
    try:
        assert run(base_args(tmp_path, engine, "Bypass")) == run_arm.EXIT_OK
        heads = [r.headers for r in engine.requests]
        assert all(h["x-gateway-bypass"] == "all" and h["x-inference-client-id"] == "eval-harness" for h in heads)
        assert len({h["x-gateway-session"] for h in heads}) == 6
    finally:
        engine.stop()


def test_transport_errors_are_never_wrong_answers_and_the_item_stays_open(tmp_path):
    faults = {"question 0": Fault("http", 500), "question 1": Fault("rst"), "question 2": Fault("nodone"),
              "question 3": Fault("error"), "question 4": Fault("fin")}
    engine = engine_for(tmp_path, faults=faults)
    try:
        code = run([*base_args(tmp_path, engine, "N"), "--attempts", "2"])
        assert code == run_arm.EXIT_OPEN
        rows = rows_of(tmp_path, "r1", "N", "gpqa")
        assert [r["id"] for r in rows] == ["5"]  # only the healthy item has a row
        errors = [json.loads(line) for line in (tmp_path / "results/r1/N/errors.jsonl").read_text(encoding="utf-8").splitlines()]
        kinds = {e["kind"] for e in errors}
        assert {"http_500", "stream_aborted", "no_finish_reason", "stream_error"} <= kinds
        assert len(errors) == 10  # five items, two attempts each
        assert not (tmp_path / "results/r1/N/gpqa.jsonl").exists()  # complete file only when everything is done
    finally:
        engine.stop()


def test_resume_skips_finished_items_and_never_rewrites_a_line(tmp_path):
    state = {"broken": True}
    gold = answering(tmp_path / "bench" if (tmp_path / "bench").exists() else (write_bench(tmp_path / "bench")), faults={})

    def decide(prompt, headers):
        if state["broken"] and ("question 1" in prompt or "question 4" in prompt):
            return Fault("http", 503)
        return gold(prompt, headers)

    engine = EvalEngine(decide).start()
    try:
        assert run([*base_args(tmp_path, engine, "N"), "--attempts", "1"]) == run_arm.EXIT_OPEN
        part = tmp_path / "results/r1/N/gpqa.part.jsonl"
        before = part.read_bytes()
        assert len(rows_of(tmp_path, "r1", "N", "gpqa")) == 4
        engine.recorder.clear()
        state["broken"] = False
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        asked = sorted(r.json["messages"][0]["content"] for r in engine.requests)
        assert len(asked) == 2 and all(("question 1" in p or "question 4" in p) for p in asked)
        assert part.read_bytes().startswith(before)  # old lines untouched, new lines appended
        assert len(rows_of(tmp_path, "r1", "N", "gpqa")) == 6
        assert (tmp_path / "results/r1/N/gpqa.jsonl").exists()
        # a third start has nothing left to do
        engine.recorder.clear()
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        assert engine.requests == []
    finally:
        engine.stop()


def test_a_torn_last_line_does_not_stop_the_resume(tmp_path):
    engine = engine_for(tmp_path)
    try:
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        part = tmp_path / "results/r1/N/gpqa.part.jsonl"
        kept = part.read_text(encoding="utf-8").splitlines()[:3]
        part.write_text("\n".join(kept) + '\n{"id": "3", "outcome": "ok", "corr', encoding="utf-8")  # crash in the middle of a write
        (tmp_path / "results/r1/N/gpqa.jsonl").unlink()
        engine.recorder.clear()
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        assert len(engine.requests) == 3  # items 3, 4, 5 again, nothing else
        lines = part.read_text(encoding="utf-8").splitlines()
        parsed = []
        for line in lines:
            try:
                parsed.append(json.loads(line)["id"])
            except ValueError:
                pass
        assert parsed == ["0", "1", "2", "3", "4", "5"]  # the torn line is skipped, the new rows are intact
    finally:
        engine.stop()


def test_cut_off_and_runaway_answers_are_counted_apart_and_carry_no_verdict(tmp_path):
    faults = {"question 0": Fault("length", text="Answer: A"), "question 1": Fault("tokens", 150_000, text="Answer: A")}
    engine = engine_for(tmp_path, faults=faults)
    try:
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        by_id = {r["id"]: r for r in rows_of(tmp_path, "r1", "N", "gpqa")}
        assert by_id["0"]["outcome"] == "abbruch" and "correct" not in by_id["0"]
        assert by_id["1"]["outcome"] == "runaway" and "correct" not in by_id["1"]
        assert by_id["2"]["outcome"] == "ok" and "correct" in by_id["2"]
    finally:
        engine.stop()


def test_injection_errors_are_attributed_by_request_id(tmp_path):
    log = tmp_path / "gateway.log"
    log.write_text("", encoding="utf-8")
    lock = threading.Lock()
    seen: dict[str, int] = {}

    def on_request(rid, headers, prompt):
        """Gateway log lines: a foreign request fails with every call, 'question 2' fails on its first call, 'question 3' always."""
        lines = [{"ts": "t", "rid": "someone-else", "ev": "inject_error", "kind": "adapter_down"}]
        with lock:
            seen[prompt] = seen.get(prompt, 0) + 1
            n = seen[prompt]
        if ("question 2" in prompt and n == 1) or "question 3" in prompt:
            lines.append({"ts": "t", "rid": rid, "ev": "inject_error", "kind": "adapter_down"})
        lines.append({"ts": "t", "rid": rid, "ev": "upstream_error", "kind": "reset"})  # transport, not injection
        with lock, log.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line) + "\n")

    engine = engine_for(tmp_path, applied=K_APPLIED, on_request=on_request)
    try:
        args = [*base_args(tmp_path, engine, "K"), "--gateway-log", str(log), "--attempts", "3", "--workers", "2"]
        assert run(args) == run_arm.EXIT_OK
        by_id = {r["id"]: r for r in rows_of(tmp_path, "r1", "K", "gpqa")}
        assert [by_id[str(i)]["inject_error"] for i in range(6)] == [0, 0, 0, 1, 0, 0]
        assert by_id["2"]["inject_blocks"] == 2  # the retry of item 2 is the row that counts
        assert seen[next(p for p in seen if "question 2" in p)] == 2
        assert seen[next(p for p in seen if "question 3" in p)] == 3  # retried up to the limit of attempts, then recorded flagged
        assert seen[next(p for p in seen if "question 0" in p)] == 1  # the foreign errors never reached item 0
        kinds = [json.loads(line)["kind"] for line in (tmp_path / "results/r1/K/errors.jsonl").read_text(encoding="utf-8").splitlines()]
        assert kinds.count("injection_error") == 3
    finally:
        engine.stop()


def test_gateway_log_index_reads_incrementally_and_only_exact_ids(tmp_path):
    path = tmp_path / "gw.log"
    path.write_text(json.dumps({"rid": "abc", "ev": "inject_error"}) + "\n" + json.dumps({"rid": "abcd", "ev": "inject_error"}) + "\n",
                    encoding="utf-8")
    index = run_arm.GatewayLogIndex(str(path))
    assert index.errors_for("abc") == 1 and index.errors_for("abcd") == 1 and index.errors_for("ab") == 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"rid": "abc", "ev": "retrieve_failed"}) + "\n")
        handle.write('{"rid": "abc", "ev": "inject_err')  # half-written line, completed later
    assert index.errors_for("abc") == 2
    with path.open("a", encoding="utf-8") as handle:
        handle.write('or"}\n')
    assert index.errors_for("abc") == 3
    assert run_arm.GatewayLogIndex(None).errors_for("abc") == 0


def test_gateway_log_index_counts_an_enrich_line_without_injection(tmp_path):
    """AP-10 logs an unreachable adapter and an unrecordable taint on the ``enrich`` line, not as an error event."""
    path = tmp_path / "gw.log"
    lines = [
        {"rid": "r1", "ev": "enrich", "protocol": False, "search": "unavailable", "search_error": "timeout"},
        {"rid": "r2", "ev": "enrich", "protocol": False, "search": "ok", "taint": "unrecorded"},
        {"rid": "r3", "ev": "enrich", "protocol": False, "search": "ok", "taint": "set"},
        {"rid": "r4", "ev": "enrich", "protocol": False, "search": "ok", "hits": 3},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    index = run_arm.GatewayLogIndex(str(path))
    assert [index.errors_for(r) for r in ("r1", "r2", "r3", "r4")] == [1, 1, 0, 0]


def test_an_arm_that_is_not_what_it_says_stops_the_run(tmp_path):
    engine = engine_for(tmp_path, applied="route=pinned; protocol=on; inject=off; toolguard=off")  # K expects inject on, protocol off
    log = tmp_path / "gateway.log"
    log.write_text("", encoding="utf-8")
    try:
        assert run([*base_args(tmp_path, engine, "K"), "--gateway-log", str(log)]) == run_arm.EXIT_NOT_EFFECTIVE
        assert rows_of(tmp_path, "r1", "K", "gpqa") == []
    finally:
        engine.stop()


def test_parse_applied_and_arm_expectations():
    assert run_arm.parse_applied("bypass=all")["bypass"] is True
    p = run_arm.parse_applied("route=pinned; protocol=on; inject=2 (skip-redundant=1); toolguard=armed")
    assert (p["protocol"], p["inject"], p["inject_blocks"]) == (("on"), "on", 2)
    assert run_arm.parse_applied("route=pinned; protocol=on; inject=off")["inject"] == "off"
    run_arm.check_effective(run_arm.ARMS["PK"], "route=shadow; protocol=on; inject=0; toolguard=off")
    run_arm.check_effective(run_arm.ARMS["P"], "route=shadow; protocol=on; inject=off; toolguard=off")
    for arm, header in (("P", "route=shadow; protocol=on; inject=on"), ("PK", "bypass=all"), ("Bypass", "route=pinned; protocol=on; inject=on")):
        try:
            run_arm.check_effective(run_arm.ARMS[arm], header)
        except run_arm.ArmNotEffective:
            continue
        raise AssertionError(arm)
    run_arm.check_effective(run_arm.ARMS["N"], None)


def test_arms_that_inject_need_a_log_and_reserved_ports_are_refused(tmp_path):
    engine = engine_for(tmp_path)
    try:
        for arm in ("P", "K", "PK"):
            code = run(base_args(tmp_path, engine, arm))
            assert code == run_arm.EXIT_USAGE if arm != "P" else code in (run_arm.EXIT_USAGE, run_arm.EXIT_NOT_EFFECTIVE)
        for port in (18000, 18102, 18104):
            args = base_args(tmp_path, engine, "N")
            args[args.index("--direct-url") + 1] = f"http://127.0.0.1:{port}"
            assert run(args) == run_arm.EXIT_USAGE
        assert not [r for r in engine.requests if r.json["model"] != "test-model"]
    finally:
        engine.stop()


def test_a_directory_of_another_run_is_not_mixed(tmp_path):
    engine = engine_for(tmp_path)
    try:
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_OK
        other = base_args(tmp_path, engine, "N")
        other[other.index("--model") + 1] = "another-model"
        assert run(other) == run_arm.EXIT_FOREIGN
        engine.recorder.clear()
        different_items = [*base_args(tmp_path, engine, "N"), "--limit", "3"]
        assert run(different_items) == run_arm.EXIT_FOREIGN
        assert engine.requests == []
    finally:
        engine.stop()


def test_an_authorisation_error_stops_the_run(tmp_path):
    engine = EvalEngine(lambda p, h: Fault("http", 403)).start()
    write_bench(tmp_path / "bench")
    try:
        assert run(base_args(tmp_path, engine, "N")) == run_arm.EXIT_FATAL
        assert len(engine.requests) == 1
        assert rows_of(tmp_path, "r1", "N", "gpqa") == []
    finally:
        engine.stop()


def test_replica_goes_to_its_own_directory_and_several_suites_run_in_one_call(tmp_path):
    engine = engine_for(tmp_path)
    try:
        args = base_args(tmp_path, engine, "N", suites_="gpqa,ifeval,humaneval")
        assert run(args) == run_arm.EXIT_OK
        assert run([*args, "--replica", "2"]) == run_arm.EXIT_OK
        assert (tmp_path / "results/r1/N-r2/gpqa.jsonl").exists()
        ife = rows_of(tmp_path, "r1", "N", "ifeval")
        assert len(ife) == 3 and "response" in ife[0] and "correct" not in ife[0]  # scored offline
        hum = rows_of(tmp_path, "r1", "N", "humaneval")
        assert len(hum) == 2 and "solution" in hum[0]
    finally:
        engine.stop()


def test_the_client_waits_for_a_slow_engine_and_its_socket_has_no_read_timeout(tmp_path):
    write_bench(tmp_path / "bench")
    decide = answering(tmp_path / "bench")

    def slow(prompt, headers):
        time.sleep(1.5)  # longer than any pause the harness could have as a limit; the double may sleep
        return decide(prompt, headers)

    engine = EvalEngine(slow).start()
    try:
        assert run([*base_args(tmp_path, engine, "N"), "--limit", "1"]) == run_arm.EXIT_OK
        assert rows_of(tmp_path, "r1", "N", "gpqa")[0]["seconds"] >= 1.4
        conn = run_arm._Connection("127.0.0.1", engine.port)
        conn.connect()
        try:
            assert conn.sock.gettimeout() is None
            assert conn.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        finally:
            conn.close()
    finally:
        engine.stop()
