"""The PII service: HTTP contract, no text in responses or logs, no limits, local-only configuration."""

from __future__ import annotations

import json
import logging
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from starlette.testclient import TestClient

from gateway.config import RESERVED_PORTS as GATEWAY_RESERVED_PORTS
from pii import service
from pii.detector import default_detector

SECRET = "Quirin Hollbach"
TEXT = f"Sehr geehrter Herr {SECRET}, IBAN DE89 3704 0044 0532 0130 00, Tel. 030 1234567."


@pytest.fixture
def client():
    with TestClient(service.create_app(default_detector())) as c:
        yield c


def test_reserved_ports_match_the_gateway():
    assert service.RESERVED_PORTS == GATEWAY_RESERVED_PORTS == {18000, 18102, 18104}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backends"] == ["rules", "lexicon"]
    assert "PERSON" in body["types"]


def test_analyze_returns_offsets_and_types_but_never_the_text(client):
    resp = client.post("/analyze", json={"text": TEXT})
    assert resp.status_code == 200
    body = resp.json()
    got = {(e["type"], TEXT[e["start"]:e["end"]]) for e in body["entities"]}
    assert ("PERSON", "Hollbach") in got or ("PERSON", SECRET) in got
    assert ("IBAN", "DE89 3704 0044 0532 0130 00") in got
    assert ("TELEFON", "030 1234567") in got
    assert "Hollbach" not in resp.text and "DE89" not in resp.text
    assert set(body["entities"][0]) >= {"start", "end", "type", "score", "source"}


def test_type_filter_and_min_score(client):
    only_iban = client.post("/analyze", json={"text": TEXT, "types": ["IBAN"]}).json()["entities"]
    assert [e["type"] for e in only_iban] == ["IBAN"]
    strict = client.post("/analyze", json={"text": TEXT, "min_score": 0.97}).json()["entities"]
    assert {e["type"] for e in strict} == {"IBAN"}


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"nope": 1}, 422),
        ({"text": 5}, 422),
        ({"text": "x", "types": "IBAN"}, 422),
        ({"text": "x", "types": ["NOPE"]}, 422),
        ({"text": "x", "min_score": 2}, 422),
        ({"text": "x", "min_score": True}, 422),
    ],
)
def test_invalid_requests(client, payload, status):
    assert client.post("/analyze", json=payload).status_code == status


def test_invalid_json_is_a_400(client):
    assert client.post("/analyze", content=b"{broken", headers={"content-type": "application/json"}).status_code == 400


def test_no_length_limit_and_empty_text(client):
    assert client.post("/analyze", json={"text": ""}).json()["entities"] == []
    big = (TEXT + "\n") * 2000  # about 150 000 characters
    body = client.post("/analyze", json={"text": big}).json()
    assert body["chars"] == len(big)
    assert sum(1 for e in body["entities"] if e["type"] == "IBAN") == 2000


def test_log_line_has_counts_and_no_content(client, caplog):
    with caplog.at_level(logging.INFO, logger="pii.service"):
        client.post("/analyze", json={"text": TEXT})
    lines = [r.getMessage() for r in caplog.records if r.name == "pii.service"]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "analyze" and record["chars"] == len(TEXT) and record["entities"]["IBAN"] == 1
    for fragment in ("Hollbach", "DE89", "030 1234567", "Herr"):
        assert fragment not in lines[0]


def test_listen_check_refuses_eval_proxy_ports():
    for port in GATEWAY_RESERVED_PORTS:
        with pytest.raises(service.ServiceConfigError):
            service.check_listen("127.0.0.1", port)
        assert service.main(["--check", "--port", str(port)]) == 2
    service.check_listen("127.0.0.1", 8765)


def test_cli_check_and_local_only_models(capsys):
    assert service.main(["--check", "--port", "8765"]) == 0
    assert json.loads(capsys.readouterr().out)["backends"] == ["rules", "lexicon"]
    for bad in ("gliner=https://example.org/m", "gliner=/does/not/exist", "spacy=relative"):
        assert service.main(["--check", "--backend", bad]) == 2


def test_real_server_on_an_ephemeral_port():
    """Start uvicorn on an OS-assigned loopback port (never a reserved one) and call it over a real socket."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    assert port not in GATEWAY_RESERVED_PORTS
    config = uvicorn.Config(service.create_app(default_detector()), log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10  # startup guard for the test only, no timeout in the service
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as http:
            assert http.get("/health").json()["status"] == "ok"
            ents = http.post("/analyze", json={"text": TEXT}).json()["entities"]
            assert any(e["type"] == "IBAN" for e in ents)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
