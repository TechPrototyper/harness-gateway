"""AP-19: das Container-Abbild. Ohne Docker- oder Podman-Dienst prüfbar, soweit das möglich ist.

Drei Ebenen:

1. Der Text des Dockerfiles und der Sperrdatei (fester Basis-Digest, Hashes, Benutzer, Werkzeugumfang, HEALTHCHECK).
2. Das Prüfskript des Abbilds (``deploy/healthcheck.py``) gegen echte Sockets.
3. Das Dateiverzeichnis, das das Dockerfile baut (nur die kopierten Dateien, nur die Umgebung der Pod-Spezifikation):
   Gateway und PII-Dienst laufen daraus als eigene Prozesse gegen die Attrappe der Engine. Das ersetzt keinen Bau,
   fängt aber fehlende Dateien und falsche Pfade ab.

Es gibt keinen Zugriff auf einen Cluster oder eine Registry.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from importlib import metadata
from pathlib import Path

import httpx
import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

from gateway.config import RESERVED_PORTS
from tests.conftest import write_restricted_sources
from tests.stubs.engine_stub import EngineStub

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"
MANIFESTS = DEPLOY / "example" / "harness-gateway"
TMP = "/" + "tmp"  # zusammengesetzt, damit diese Datei den verbotenen Pfad nicht selbst enthält


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return (DEPLOY / "Dockerfile").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def code(dockerfile: str) -> str:
    """Das Dockerfile ohne Kommentarzeilen, Fortsetzungszeilen zu einer Zeile verbunden."""
    stripped = "\n".join(ln for ln in dockerfile.splitlines() if not ln.lstrip().startswith("#"))
    return re.sub(r"\\\n\s*", " ", stripped)


# --------------------------------------------------------------------------- 1. Dockerfile und Sperrdatei


def test_the_base_image_is_a_version_with_a_digest_in_both_stages(code):
    match = re.search(r"(?m)^ARG BASE_IMAGE=(python:3\.13\.\d+-slim-bookworm@sha256:[0-9a-f]{64})$", code)
    assert match, "BASE_IMAGE muss Version UND Digest des Index nennen"
    froms = re.findall(r"(?m)^FROM (\S+) AS (\w+)$", code)
    assert froms == [("${BASE_IMAGE}", "build"), ("${BASE_IMAGE}", "runtime")]
    assert ":latest" not in code


def test_the_image_version_label_is_the_package_version(code):
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    match = re.search(r"^ARG VERSION=(\S+)$", code, re.M)
    assert match and match.group(1) == project["project"]["version"]


def test_python_packages_come_from_the_lock_file_with_hashes_and_nothing_else(code):
    pip_lines = [ln for ln in code.splitlines() if "pip" in ln and "install" in ln]
    assert len(pip_lines) == 1, "genau ein Installationsschritt"
    line = pip_lines[0]
    assert "--require-hashes" in line and "--only-binary=:all:" in line and "--no-deps" in line
    assert "-r requirements.lock" in line
    assert "COPY deploy/requirements.lock ./requirements.lock" in code
    assert "apt-get install" not in code and "apt install" not in code


def test_security_updates_of_the_base_are_pulled_before_apt_is_removed(code):
    """Ein Schritt `apt-get upgrade` (nur Aktualisierungen, nichts Neues), vor dem Entfernen von apt, ohne Listen im Abbild."""
    runtime = code[code.index("AS runtime"):]
    upgrade = runtime.index("apt-get upgrade")
    assert "apt-get update" in runtime[:upgrade]
    assert upgrade < runtime.index("rm -f /usr/bin/apt")
    assert "rm -rf /var/lib/apt/lists/*" in runtime[upgrade:runtime.index("groupadd")]


def _lock_entries() -> dict[str, tuple[str, list[str]]]:
    text = (DEPLOY / "requirements.lock").read_text(encoding="utf-8")
    entries: dict[str, tuple[str, list[str]]] = {}
    for block in re.findall(r"(?m)^([A-Za-z0-9._-]+)==(\S+) \\\n((?:    --hash=sha256:[0-9a-f]{64}(?: \\)?\n?)+)", text):
        name, version, hashes = block
        entries[name.lower().replace("_", "-")] = (version, re.findall(r"sha256:([0-9a-f]{64})", hashes))
    return entries


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_every_dependency_of_pyproject_is_locked_exactly_with_a_hash():
    lock = _lock_entries()
    assert lock, "Sperrdatei nicht lesbar"
    for spec in _pyproject()["project"]["dependencies"]:
        requirement = Requirement(spec)
        name = requirement.name.lower().replace("_", "-")
        assert name in lock, f"{name} fehlt in deploy/requirements.lock"
        version, hashes = lock[name]
        assert requirement.specifier.contains(Version(version)), f"{name}=={version} verletzt {requirement.specifier}"
        assert hashes, name
    for name, (version, hashes) in lock.items():
        assert re.fullmatch(r"\d[\w.]*", version), (name, version)
        assert hashes and len(set(hashes)) == len(hashes), name


def test_the_lock_file_is_closed_over_the_dependencies_of_its_own_packages():
    """Jede Abhängigkeit eines gesperrten Pakets (ohne Extras) steht selbst in der Sperrdatei."""
    lock = _lock_entries()
    checked = 0
    for name in lock:
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            continue
        for raw in requires:
            requirement = Requirement(raw)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            dep = requirement.name.lower().replace("_", "-")
            assert dep in lock, f"{name} braucht {dep}, das nicht gesperrt ist"
            checked += 1
    assert checked > 5, "die Prüfung hat nichts gesehen (Pakete nicht installiert?)"


def test_the_lock_file_carries_no_optional_ml_packages_and_only_pinned_names():
    lock = _lock_entries()
    for forbidden in ("numpy", "onnxruntime", "tokenizers", "scipy", "scikit-learn", "spacy", "torch", "transformers", "presidio-analyzer"):
        assert forbidden not in lock, forbidden
    text = (DEPLOY / "requirements.lock").read_text(encoding="utf-8")
    assert "git+" not in text and "http://" not in text and "--index-url" not in text and "--extra-index-url" not in text


def test_the_runtime_runs_as_the_manifest_user_and_starts_the_gateway(code):
    runtime = code.split("AS runtime", 1)[1]
    assert re.search(r"(?m)^USER 10001:10001$", runtime)
    assert "--uid 10001" in runtime and "--gid 10001" in runtime
    assert re.search(r'(?m)^ENTRYPOINT \["python", "-m", "gateway"\]$', runtime)
    assert re.search(r"(?m)^EXPOSE 8080$", runtime)
    assert "PYTHONPATH=/app" in runtime
    assert runtime.index("USER 10001:10001") > runtime.index("COPY gateway /app/gateway"), "USER erst nach den Kopien"
    assert "COPY pii /app/pii" in runtime, "der Sidecar läuft aus demselben Abbild"
    pod = yaml.safe_load((MANIFESTS / "deployment.yaml").read_text(encoding="utf-8"))["spec"]["template"]["spec"]
    assert pod["securityContext"]["runAsUser"] == 10001 and pod["securityContext"]["runAsGroup"] == 10001


def test_the_runtime_has_no_package_manager_no_pip_no_download_tool_and_no_bash(code):
    runtime = code.split("AS runtime", 1)[1]
    removed = re.search(r"(?m)^RUN groupadd .*$", runtime)
    assert removed, "Aufräumschritt fehlt"
    for gone in ("/usr/bin/apt-get", "/usr/bin/apt", "/usr/bin/bash", "/usr/local/bin/pip", "ensurepip", "site-packages/setuptools*", "site-packages/pip*"):
        assert gone in removed.group(0), gone
    for tool in ("curl", "wget", "git", "gcc", "make", "netcat", "nc", "ssh", "telnet"):
        assert not re.search(rf"\b{tool}\b", code), tool
    assert "--without-pip" in code, "die Umgebung des Abbilds bekommt kein eigenes pip"


def test_the_shell_tools_the_manifests_call_are_exactly_the_ones_the_image_keeps():
    """Was die Pod-Spezifikation im Abbild aufruft, darf der Aufräumschritt des Dockerfiles nicht entfernt haben."""
    kept = {"sh", "install", "basename", "sleep", "python"}
    spec = yaml.safe_load((MANIFESTS / "deployment.yaml").read_text(encoding="utf-8"))["spec"]["template"]["spec"]
    used: set[str] = set()
    for container in [*spec["initContainers"], *spec["containers"]]:
        for command in (container.get("command") or [])[:1]:
            used.add(Path(command).name)
        for hook in (container.get("lifecycle") or {}).values():
            used.add(hook["exec"]["command"][0])
        for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
            if "exec" in container.get(probe, {}):
                used.add(container[probe]["exec"]["command"][0])
    script = next(c for c in spec["initContainers"] if c["name"] == "secrets-init")["args"][0]
    builtins_and_keywords = {"set", "umask", "for", "if", "fi", "done", "echo", "then", "do", "[", "else"}
    for line in script.splitlines():
        words = line.strip().split()
        if not words or words[0].startswith("#") or re.match(r"[A-Za-z_]+=", words[0]):
            continue
        if words[0] not in builtins_and_keywords:
            used.add(words[0])
    used.update(re.findall(r"\$\(([a-z]+)", script))
    assert used <= kept, used - kept
    assert {"install", "basename", "sleep"} <= used, "die Liste der behaltenen Werkzeuge wäre sonst ohne Grund länger"


def test_the_healthcheck_asks_the_gateway_health_endpoint_and_never_the_data_path(code):
    health = re.search(r'(?m)^HEALTHCHECK (.*) CMD (\[.*\])$', code)
    assert health, "HEALTHCHECK fehlt"
    assert json.loads(health.group(2)) == ["python", "/app/healthcheck.py"]
    options = dict(re.findall(r"--([a-z-]+)=(\S+)", health.group(1)))
    assert set(options) == {"interval", "timeout", "start-period", "retries"}
    script = (DEPLOY / "healthcheck.py").read_text(encoding="utf-8")
    body = script.split('"""', 2)[2]  # ohne den Kopftext
    assert "/_gw/health" in body and "/v1/" not in body
    assert "/app/healthcheck.py" in code and "COPY deploy/healthcheck.py /app/healthcheck.py" in code


def test_no_time_limit_for_requests_no_token_limit_and_no_tmp_in_the_image_files(dockerfile, code):
    assert TMP not in dockerfile
    # Zeitangaben stehen nur im HEALTHCHECK (Prüfung selbst, nicht Datenpfad); sonst nirgends im ausführbaren Teil.
    without_health = re.sub(r"(?m)^HEALTHCHECK .*$", "", code)
    for word in ("timeout", "max_tokens", "max-tokens"):
        assert word not in without_health.lower(), word
    for name in ("healthcheck.py",):
        text = (DEPLOY / name).read_text(encoding="utf-8")
        assert TMP not in text, name
        assert "max_tokens" not in text.lower()
    # das Prüfskript setzt keine Zeitgrenze selbst (der HEALTHCHECK tut es von außen), und es läuft nur lokal
    script = (DEPLOY / "healthcheck.py").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^[^#\"]*\btimeout\s*=", script)


def _copied_sources(code: str) -> list[tuple[str, str]]:
    return re.findall(r"(?m)^COPY (?!--from)(\S+) (\S+)$", code)


def test_everything_the_dockerfile_copies_exists_and_is_allowed_by_the_ignore_file(code):
    copies = _copied_sources(code)
    assert {dst for _, dst in copies} == {"./requirements.lock", "/app/gateway", "/app/pii", "/app/healthcheck.py"}
    ignore = (DEPLOY / "Dockerfile.dockerignore").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in ignore.splitlines() if ln.strip() and not ln.startswith("#")]
    assert lines[0] == "**", "alles verboten, dann Ausnahmen"
    allowed = {ln[1:] for ln in lines if ln.startswith("!")}
    for source, _ in copies:
        assert (ROOT / source).exists(), source
        assert source in allowed or f"{source}/**" in allowed, f"{source} ist im Kontext nicht erlaubt"
    forbidden_tops = {"tests", "eval", "runs", "spikes", "build", "bench", "article", "litellm-patch", "docs", "tools"}
    assert not any(entry.split("/")[0] in forbidden_tops for entry in allowed), "Tests, Läufe und Daten bleiben draußen"





# --------------------------------------------------------------------------- 2. das Prüfskript


def _load_healthcheck():
    import importlib.util

    spec = importlib.util.spec_from_file_location("image_healthcheck", DEPLOY / "healthcheck.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Health(http.server.BaseHTTPRequestHandler):
    status = 200
    seen: list[str] = []

    def do_GET(self) -> None:  # noqa: N802 - Name der Basisklasse
        type(self).seen.append(self.path)
        self.send_response(type(self).status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


def _serve(status: int):
    handler = type("H", (_Health,), {"status": status, "seen": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    assert server.server_address[1] not in RESERVED_PORTS
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, handler


def free_port() -> int:
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in RESERVED_PORTS:
            return port


def test_healthcheck_exits_0_on_200_and_1_on_503_and_when_nothing_listens():
    module = _load_healthcheck()
    ok, ok_handler = _serve(200)
    drain, _ = _serve(503)
    try:
        ok_port, drain_port = ok.server_address[1], drain.server_address[1]
        assert module.health_url({"GATEWAY_PORT": str(ok_port)}) == f"http://127.0.0.1:{ok_port}/_gw/health"
        assert module.check(f"http://127.0.0.1:{ok_port}/_gw/health") is True
        assert ok_handler.seen == ["/_gw/health"]
        assert module.check(f"http://127.0.0.1:{drain_port}/_gw/health") is False, "Drain (503) gilt als Fehlschlag"
        assert module.check(f"http://127.0.0.1:{free_port()}/_gw/health") is False
        assert module.check("file:///etc/passwd") is False and module.check("not a url") is False
        assert module.health_url({}) == "http://127.0.0.1:8080/_gw/health"
        assert module.health_url({"HEALTHCHECK_URL": "http://127.0.0.1:8765/health", "GATEWAY_PORT": "1"}) == "http://127.0.0.1:8765/health"
    finally:
        ok.shutdown()
        drain.shutdown()


def test_healthcheck_ignores_a_proxy_in_the_environment():
    ok, handler = _serve(200)
    try:
        port = ok.server_address[1]
        env = {"PATH": os.environ["PATH"], "GATEWAY_PORT": str(port), "http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}
        result = subprocess.run([sys.executable, str(DEPLOY / "healthcheck.py")], env=env, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert handler.seen == ["/_gw/health"]
    finally:
        ok.shutdown()


# --------------------------------------------------------------------------- 3. das gebaute Dateiverzeichnis, gegen die Attrappe


def _wait_http(url: str, proc: subprocess.Popen, log: Path, *, expect: int = 200) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"Prozess endete früh ({proc.returncode}): {log.read_text(encoding='utf-8', errors='replace')[-2000:]}")
        try:
            if httpx.get(url, timeout=2).status_code == expect:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    pytest.fail(f"{url} antwortet nicht: {log.read_text(encoding='utf-8', errors='replace')[-2000:]}")


@pytest.fixture
def image_tree(tmp_path: Path, code: str) -> Path:
    """Das Verzeichnis /app des Abbilds: genau die Ziele der COPY-Zeilen des Dockerfiles, nichts sonst aus dem Repository."""
    app = tmp_path / "app"
    app.mkdir()
    for source, destination in _copied_sources(code):
        if not destination.startswith("/app/"):
            continue
        target = app / destination.removeprefix("/app/")
        if (ROOT / source).is_dir():
            shutil.copytree(ROOT / source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(ROOT / source, target)
    return app


def _image_environment(app: Path, tmp_path: Path, **extra: str) -> dict[str, str]:
    """Wie im Container: PYTHONPATH=/app, kein Repository im Suchpfad, kein Zugriff auf Cloud-Zugangsdaten."""
    return {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(app),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HOME": str(tmp_path),
        **extra,
    }


def test_the_files_the_image_copies_are_enough_to_start_gateway_and_pii_service(image_tree, tmp_path):
    """Gateway und PII-Dienst aus dem Verzeichnis des Abbilds, mit der Umgebung der Pod-Spezifikation, gegen die Attrappe."""
    assert sorted(p.name for p in image_tree.iterdir()) == ["gateway", "healthcheck.py", "pii"]
    deployment = yaml.safe_load((MANIFESTS / "deployment.yaml").read_text(encoding="utf-8"))
    gateway_spec = next(c for c in deployment["spec"]["template"]["spec"]["containers"] if c["name"] == "gateway")
    manifest_env = {e["name"]: e["value"] for e in gateway_spec["env"]}
    pii_spec = next(c for c in deployment["spec"]["template"]["spec"]["initContainers"] if c["name"] == "pii")
    pii_args = pii_spec["args"]

    restricted = write_restricted_sources(tmp_path / "private")
    pii_port, gateway_port = free_port(), free_port()
    assert pii_args[:2] == ["--host", "127.0.0.1"]
    logs = {name: tmp_path / f"{name}.log" for name in ("pii", "gateway")}
    procs: list[subprocess.Popen] = []
    with EngineStub() as engine:
        try:
            with logs["pii"].open("wb") as pii_log:
                pii = subprocess.Popen(
                    [sys.executable, *pii_spec["command"][1:], "--host", "127.0.0.1", "--port", str(pii_port)],
                    cwd=image_tree, env=_image_environment(image_tree, tmp_path), stdout=pii_log, stderr=subprocess.STDOUT,
                )
            procs.append(pii)
            _wait_http(f"http://127.0.0.1:{pii_port}/health", pii, logs["pii"])

            # die Umgebung der Pod-Spezifikation, nur Pfade, Port und Ziele auf die Übungsumgebung umgebogen
            env = _image_environment(
                image_tree,
                tmp_path,
                **{k: v for k, v in manifest_env.items() if k.startswith("GATEWAY_")},
            )
            env.update(
                GATEWAY_HOST="127.0.0.1",
                GATEWAY_PORT=str(gateway_port),
                GATEWAY_UPSTREAM_URL=engine.url,
                GATEWAY_PII_URL=f"http://127.0.0.1:{pii_port}",
                GATEWAY_POLICY_FILE=str(MANIFESTS / "policy.yaml"),
                GATEWAY_DATA_DIR=str(tmp_path / "data"),
                GATEWAY_RESTRICTED_SOURCES_FILE=str(restricted),
                TMPDIR=str(tmp_path / "data"),
            )
            env.pop("GATEWAY_SECRETS_DIR", None)
            env.pop("GATEWAY_STATE_KEY_FILE", None)
            (tmp_path / "data").mkdir()
            with logs["gateway"].open("wb") as gateway_log:
                gateway = subprocess.Popen(
                    [sys.executable, "-m", "gateway"], cwd=image_tree, env=env, stdout=gateway_log, stderr=subprocess.STDOUT
                )
            procs.append(gateway)
            base = f"http://127.0.0.1:{gateway_port}"
            _wait_http(base + "/_gw/health", gateway, logs["gateway"])

            # das Prüfskript des Abbilds, so wie es der HEALTHCHECK aufruft
            check_env = {"PATH": os.environ["PATH"], "GATEWAY_PORT": str(gateway_port)}
            check = subprocess.run([sys.executable, str(image_tree / "healthcheck.py")], env=check_env, check=False)
            assert check.returncode == 0

            status = httpx.get(base + "/_gw/status", timeout=10).json()
            assert status["restricted_sources"]["status"] == "ok"
            assert status["tokens"]["unusable_secrets"] == 0
            assert httpx.get(base + "/_gw/metrics", timeout=10).status_code == 200

            # eine Anfrage durch das Gateway zur Attrappe: byte-gleich zur direkten (X-Gateway-Bypass: all)
            body = json.dumps({"model": "stub-model", "stream": True, "messages": [{"role": "user", "content": "hallo MODE:ntok=8"}]}).encode()
            headers = {"Content-Type": "application/json", "X-Gateway-Bypass": "all"}
            direct = httpx.post(engine.url + "/v1/chat/completions", content=body, headers=headers, timeout=30)
            via = httpx.post(base + "/v1/chat/completions", content=body, headers=headers, timeout=30)
            assert via.status_code == direct.status_code == 200
            assert via.content == direct.content

            # SIGTERM ohne laufende Ströme: Drain ist sofort fertig, Ausgang 0
            gateway.send_signal(signal.SIGTERM)
            assert gateway.wait(timeout=30) == 0, logs["gateway"].read_text(encoding="utf-8", errors="replace")[-1500:]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()  # nur die eigenen Prozesse, über ihr Handle
                    proc.wait(timeout=10)
    log_text = logs["gateway"].read_text(encoding="utf-8", errors="replace")
    assert "Traceback" not in log_text, log_text[-1500:]
    assert not any(p.name == "__pycache__" for p in image_tree.rglob("*")), "mit PYTHONDONTWRITEBYTECODE wird nichts geschrieben"


def test_the_kustomization_names_the_image_by_a_version_or_a_sha256_digest_never_latest():
    kustomization = yaml.safe_load((MANIFESTS / "kustomization.yaml").read_text(encoding="utf-8"))
    (entry,) = kustomization["images"]
    assert entry["name"] == "registry.example.internal/llm/harness-gateway"
    digest, tag = entry.get("digest"), entry.get("newTag")
    assert bool(digest) != bool(tag), "entweder Digest (nach dem Bau) oder Etikett (davor), nie beides"
    if digest:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    else:
        assert re.fullmatch(r"\d+\.\d+\.\d+", tag), tag
