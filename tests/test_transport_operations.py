"""Operation: drain on SIGTERM, keepalive on accepted sockets, the four time points, log and metrics hygiene."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

from gateway.transport.upstream import expected_keepalive
from tests.test_transport_failures import stream_events
from tests.test_transport_passthrough import chat_body

# --------------------------------------------------------------------------- drain


def _start_slow_stream(url: str, rid: str, result: dict, text: str = "x MODE:slow=0.3 MODE:ntok=10") -> threading.Thread:
    first_bytes = threading.Event()
    result["first_bytes"] = first_bytes

    def run() -> None:
        try:
            with httpx.Client(timeout=60) as client, client.stream(
                "POST",
                url + "/v1/chat/completions",
                content=chat_body(text, stream=True),
                headers={"Content-Type": "application/json", "X-Request-Id": rid},
            ) as response:
                result["status"] = response.status_code
                chunks = []
                for chunk in response.iter_raw():
                    chunks.append(chunk)
                    first_bytes.set()
                result["body"] = b"".join(chunks)
        except Exception as exc:  # noqa: BLE001 - reported to the test
            result["error"] = exc
            first_bytes.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_drain_rejects_new_requests_and_lets_the_running_stream_finish(gateway):
    result: dict = {}
    thread = _start_slow_stream(gateway.url, "drain-1", result)
    assert result["first_bytes"].wait(5)
    gateway.gw.registry.begin_drain()

    health = httpx.get(gateway.url + "/_gw/health", timeout=5)
    assert health.status_code == 503 and health.json() == {"status": "draining"}
    rejected = httpx.post(
        gateway.url + "/v1/chat/completions",
        content=chat_body("late", stream=False),
        headers={"Content-Type": "application/json", "X-Request-Id": "drain-2"},
        timeout=5,
    )
    assert rejected.status_code == 503
    error = rejected.json()["error"]
    assert error["code"] == "draining" and error["retryable"] is True and error["request_id"] == "drain-2"
    assert rejected.headers["retry-after"] == "5"

    thread.join(15)
    assert "error" not in result and result["status"] == 200
    assert result["body"].rstrip().endswith(b"data: [DONE]"), "the running stream ends regularly"
    assert gateway.wait_idle()
    assert gateway.gw.registry.totals["rejected"] == 1


def test_sigterm_in_the_server_drains_then_stops_without_cutting_the_stream(gateway):
    result: dict = {}
    thread = _start_slow_stream(gateway.url, "sigterm-1", result)
    assert result["first_bytes"].wait(5)
    gateway.sigterm()
    assert gateway.gw.registry.draining is True
    thread.join(15)
    assert result.get("status") == 200 and result["body"].rstrip().endswith(b"data: [DONE]")
    assert gateway.stopped.wait(10), "the server exits once the last request has ended"
    assert any(line["ev"] == "drain" for line in gateway.log_lines())


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_real_sigterm_to_the_process_under_load(repo_root, tmp_path, engine_stub):
    port = _free_port()
    log_dir = tmp_path / "proc-log"
    env = {
        **os.environ,
        "GATEWAY_PORT": str(port),
        "GATEWAY_UPSTREAM_URL": engine_stub.url,
        "GATEWAY_LOG_DIR": str(log_dir),
        "GATEWAY_DATA_DIR": str(tmp_path / "proc-data"),
    }
    env.pop("GATEWAY_POLICY_FILE", None)
    process = subprocess.Popen(
        [sys.executable, "-m", "gateway"], cwd=repo_root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                if httpx.get(url + "/_gw/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise AssertionError("gateway process did not come up")
        result: dict = {}
        thread = _start_slow_stream(url, "proc-sigterm", result)
        assert result["first_bytes"].wait(5)
        process.send_signal(signal.SIGTERM)
        thread.join(20)
        assert result.get("status") == 200 and result["body"].rstrip().endswith(b"data: [DONE]")
        assert process.wait(20) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
    log = (log_dir / "gateway.log").read_text(encoding="utf-8")
    assert '"ev": "drain"' in log and '"ev": "stop"' in log


# --------------------------------------------------------------------------- keepalive on the accepted sockets


def test_accepted_sockets_get_keepalive(gateway):
    with socket.create_connection(("127.0.0.1", gateway.port), timeout=5) as sock:
        sock.sendall(b"GET /_gw/health HTTP/1.1\r\nHost: x\r\n\r\n")
        assert b"200" in sock.recv(4096)
    audit = gateway.gw.inbound.snapshot()
    assert audit["connections"] >= 1 and audit["failures"] == 0
    assert audit["last"] == expected_keepalive(gateway.settings)


def test_outgoing_socket_options_are_audited_and_reported(gateway, engine_stub):
    httpx.get(gateway.url + "/v1/models", timeout=5)
    seen = gateway.gw.registry.upstream_socket
    assert seen == expected_keepalive(gateway.settings)
    assert not [line for line in gateway.log_lines() if line["ev"] == "keepalive_missing"]
    status = httpx.get(gateway.url + "/_gw/status", timeout=5).json()["transport"]
    assert status["upstream_socket"] == seen and status["inbound_keepalive"]["connections"] >= 1


# --------------------------------------------------------------------------- the four time points


def test_each_request_records_forward_first_byte_and_last_byte(gateway):
    response, _ = stream_events(gateway.url, "x MODE:slow=0.1 MODE:ntok=5", "times-1")
    assert response.status_code == 200
    assert gateway.wait_for_event("times-1", "end")
    recent = httpx.get(gateway.url + "/_gw/status", timeout=5).json()["transport"]["recent"]
    entry = next(item for item in recent if item["request_id"] == "times-1")
    assert 0 <= entry["forward_after_s"] <= entry["first_byte_after_s"] <= entry["last_byte_after_s"]
    assert entry["last_byte_after_s"] >= 0.3 and entry["sse"] is True and entry["reason"] == "ok"
    assert entry["bytes_in"] > 0 and entry["bytes_out"] >= entry["bytes_in"]  # the gateway field adds bytes


def test_running_requests_are_visible_with_their_state(gateway, engine_stub):
    result: dict = {}
    thread = _start_slow_stream(gateway.url, "live-1", result, "x MODE:slow=0.3 MODE:ntok=8")
    assert result["first_bytes"].wait(5)
    active = httpx.get(gateway.url + "/_gw/status", timeout=5).json()["transport"]["active"]
    mine = next(item for item in active if item["request_id"] == "live-1")
    assert mine["state"] == "streaming" and mine["first_byte_after_s"] is not None and mine["sse"] is True
    metrics = httpx.get(gateway.url + "/_gw/metrics", timeout=5).text
    assert "gw_inflight 1" in metrics
    thread.join(15)
    assert gateway.wait_idle()


# --------------------------------------------------------------------------- hygiene of log and metrics


def test_log_and_status_never_contain_prompts_or_query_strings(gateway):
    secret = "Mandantengeheimnis-4711"
    body = chat_body(f"{secret} MODE:ntok=4", stream=True)
    httpx.post(
        gateway.url + "/v1/chat/completions?api-version=" + secret,
        content=body,
        headers={"Content-Type": "application/json", "X-Request-Id": "hygiene-1"},
        timeout=30,
    )
    assert gateway.wait_for_event("hygiene-1", "end")
    log_text = open(gateway.gw.log.path, encoding="utf-8").read()
    assert secret not in log_text and "tok0" not in log_text
    status_text = httpx.get(gateway.url + "/_gw/status", timeout=5).text
    assert secret not in status_text and secret not in httpx.get(gateway.url + "/_gw/metrics", timeout=5).text
    for line in gateway.events("hygiene-1"):
        assert line["rid"] == "hygiene-1"


def test_the_log_lines_of_a_request_tell_its_story(gateway):
    stream_events(gateway.url, "x MODE:ntok=3", "story-1")
    assert gateway.wait_for_event("story-1", "end")
    events = [line["ev"] for line in gateway.events("story-1")]
    assert events == ["recv", "resolve", "forward", "first_byte", "end"]
    end = gateway.events("story-1")[-1]
    assert end["reason"] == "ok" and end["status"] == 200 and end["sse"] is True and end["bytes"] > 0


def test_metrics_page_has_the_watchdog_gauges_and_error_counters(gateway):
    stream_events(gateway.url, "x MODE:fin MODE:after=2", "metrics-1")
    assert gateway.wait_for_event("metrics-1", "end")
    text = httpx.get(gateway.url + "/_gw/metrics", timeout=5).text
    for name in ("gw_inflight", "gw_stream_idle_seconds_max", "gw_upstream_errors_total", "gw_requests_total"):
        assert f"# TYPE {name} " in text
    assert 'gw_upstream_errors_total{kind="closed_mid_message",stage="read"} 1' in text
    assert 'gw_requests_total{outcome="upstream_read_error",status="2xx"} 1' in text


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
def test_all_methods_are_passed_through_not_blocked(gateway, method):
    # the engine stub knows only GET and POST and answers anything else with its own 501: it was reached
    response = httpx.request(method, gateway.url + "/v1/models", timeout=5)
    assert response.status_code == 501
    if method != "HEAD":
        assert "Unsupported method" in response.text


def test_chunked_request_body_is_streamed_on_with_chunked_framing(make_gateway):
    from tests.test_transport_failures import read_request  # noqa: F401 - same helper family

    captured: dict = {}
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(2)

    def serve() -> None:
        conn, _ = server.accept()
        with conn:
            data = b""
            while not data.endswith(b"0\r\n\r\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            captured["raw"] = data
            body = b'{"ok":true}'
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
            )

    threading.Thread(target=serve, daemon=True).start()
    try:
        gateway = make_gateway(upstream_url=f"http://127.0.0.1:{server.getsockname()[1]}")

        def pieces():
            yield b"first-"
            yield b"second"

        response = httpx.post(gateway.url + "/v1/audio/transcriptions", content=pieces(), timeout=10)
    finally:
        server.close()
    assert response.json() == {"ok": True}
    head, _, body = captured["raw"].partition(b"\r\n\r\n")
    lowered = head.lower()
    assert b"transfer-encoding: chunked" in lowered and b"content-length" not in lowered
    assert b"host: 127.0.0.1:" in lowered
    assert body.endswith(b"0\r\n\r\n") and b"first-" in body and b"second" in body


def test_client_that_leaves_during_the_upload_is_noticed(gateway, engine_stub):
    with socket.create_connection(("127.0.0.1", gateway.port), timeout=5) as sock:
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            b"Content-Length: 5000\r\nX-Request-Id: upload-gone\r\n\r\n" + b"{" * 10
        )
        time.sleep(0.3)
    line = gateway.wait_for_event("upload-gone", "client_gone")
    assert line is not None and line["stage"] == "request_body"
    end = gateway.wait_for_event("upload-gone", "end")
    assert end is not None and end["reason"] == "client_gone"
    assert gateway.wait_idle()
    # the engine got the headers and the ten bytes that existed; the connection was closed, no complete body ever arrived
    assert all(len(r.body) <= 10 for r in engine_stub.chat_requests)
