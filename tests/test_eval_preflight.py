"""AP-20: the start check refuses limits in scripts and environment, and the request body never carries one."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval import preflight, run_arm
from tests.eval_support import EvalEngine, base_args, run

CAP = "max" + "_tokens"


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "line",
    [
        f"body = {{'model': m, '{CAP}': 4096}}",
        f"resp = chat(messages, {CAP}=2048)",
        f'"{CAP}": 100,',
        "max_completion" + "_tokens = 5",
        "urllib.request.urlopen(req, timeout=900)",
        "sock.settimeout(30)",
        "client = httpx.Client(timeout=httpx.Timeout(10, read=60))",
        "curl --max" + "-time 600 http://x",
        "REQUEST_" + "TIMEOUT = 300",
        "MAX_TOKENS" + "_OVERRIDE=16384 python run.py",
        "CODER" + "_MAX=8000",
    ],
)
def test_scripts_with_a_limit_are_found(tmp_path, line):
    path = write(tmp_path, "run.py", line + "\n")
    assert preflight.scan_file(path), line


@pytest.mark.parametrize(
    "line",
    [
        "urllib.request.urlopen(req, timeout=None)",
        "sock = socket.create_connection((host, port), 10.0)",
        "connect_timeout = 10",
        "conn = httpx.Timeout(connect=10.0, read=None)",
        "# max" + "_tokens=4096 was the old cap",
        "sock.settimeout(None)",
        "time.sleep(60)",
    ],
)
def test_harmless_lines_pass(tmp_path, line):
    assert not preflight.scan_file(write(tmp_path, "ok.py", line + "\n"))


def test_environment_limits_are_found_and_values_are_not_shown():
    env = {"PATH": "/usr/bin", "MAX_TOKENS" + "_OVERRIDE": "16384", "CODER" + "_MAX": "8000", "HTTP_TIMEOUT": "30",
           "CONNECT_TIMEOUT": "10", "READ_TIMEOUT": "0", "SOMETHING": "x"}
    found = preflight.scan_environment(env)
    names = " ".join(f.where for f in found)
    assert "MAX_TOKENS_OVERRIDE" in names and "CODER_MAX" in names and "HTTP_TIMEOUT" in names
    assert "CONNECT_TIMEOUT" not in names and "READ_TIMEOUT" not in names  # connect is allowed, 0 means off
    assert not any("16384" in str(f) or "8000" in str(f) for f in found)


def test_directory_scan_and_missing_script(tmp_path):
    write(tmp_path, "a.sh", "curl --max" + "-time 5 x\n")
    write(tmp_path, "b.py", "x = 1\n")
    assert len(preflight.scan_paths([tmp_path])) == 1
    assert preflight.scan_paths([tmp_path / "gone.py"])[0].kind == "script not found"


def test_assert_no_caps_looks_into_nested_objects():
    preflight.assert_no_caps({"model": "m", "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
    with pytest.raises(ValueError):
        preflight.assert_no_caps({"model": "m", CAP: 5})
    with pytest.raises(ValueError):
        preflight.assert_no_caps({"extra": [{"nested": {"max_completion" + "_tokens": 5}}]})
    with pytest.raises(ValueError):
        run_arm.build_body("m", "p", {CAP: 10})


def test_the_harness_itself_is_clean():
    assert preflight.scan_paths(preflight.harness_scripts()) == []
    assert preflight.run_preflight([], {"PATH": "/usr/bin"}) == []


def test_run_is_refused_by_environment_script_or_extra_body_and_sends_nothing(tmp_path):
    engine = EvalEngine(lambda prompt, headers: "Answer: A").start()
    try:
        args = base_args(tmp_path, engine, "N")
        assert run(args, env={"MAX_TOKENS" + "_OVERRIDE": "4096"}) == run_arm.EXIT_PREFLIGHT
        poisoned = write(tmp_path, "client.py", f"requests.post(u, json={{'{CAP}': 8}})\nx = foo(timeout=120)\n")
        assert run([*args, "--scan", str(poisoned)]) == run_arm.EXIT_PREFLIGHT
        assert run([*args[:-2], "--extra-json", '{"' + CAP + '": 100}']) == run_arm.EXIT_PREFLIGHT
        assert engine.requests == []
        assert not (tmp_path / "results").exists()
    finally:
        engine.stop()


def test_dry_run_passes_the_check_and_sends_nothing(tmp_path, capsys):
    engine = EvalEngine(lambda prompt, headers: "Answer: A").start()
    try:
        assert run([*base_args(tmp_path, engine, "N"), "--dry-run"]) == run_arm.EXIT_OK
        assert "Trockenlauf" in capsys.readouterr().out
        assert engine.requests == []
    finally:
        engine.stop()
