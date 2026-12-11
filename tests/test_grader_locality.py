"""Bewerter (AP-20): der LLM-Richter ist nur ein lokales Modell."""

from __future__ import annotations

import pytest

from eval.grader import locality


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/v1", "http://localhost:9000/v1", "http://10.1.2.3:8000", "https://192.168.0.5/v1", "http://[::1]:8000/v1",
    "http://100.64.1.2:8000/v1", "http://169.254.1.1:80",
])
def test_local_targets_are_accepted(url):
    assert locality.ensure_local_url(url) == url


@pytest.mark.parametrize("url", [
    "https://api.openai.com/v1", "http://8.8.8.8:8000", "https://api.pinference.ai/api/v1", "ftp://127.0.0.1/", "http://",
    "http://user:pw@127.0.0.1:8000", "http://0.0.0.0:8000", "http://[2001:4860:4860::8888]/v1", "http://127.0.0.1:99999",
])
def test_cloud_and_odd_targets_are_refused(url):
    with pytest.raises(locality.NotLocal):
        locality.ensure_local_url(url)


@pytest.mark.parametrize("port", [18000, 18102, 18104])
def test_reserved_ports_of_the_running_evals_are_never_used(port):
    with pytest.raises(locality.NotLocal, match="reserviert"):
        locality.ensure_local_url(f"http://127.0.0.1:{port}/v1")


def test_names_count_only_if_every_resolution_is_local():
    assert locality.ensure_local_url("http://gpu-b.lab/v1", resolver=lambda h: ["10.0.0.7"])
    with pytest.raises(locality.NotLocal, match="nicht ausschließlich lokal"):
        locality.ensure_local_url("http://mixed.lab/v1", resolver=lambda h: ["10.0.0.7", "93.184.216.34"])
    with pytest.raises(locality.NotLocal, match="öffentlich|nicht lokal|nicht ausschließlich"):
        locality.ensure_local_url("http://example.org/v1", resolver=lambda h: ["93.184.216.34"])


def test_unresolvable_names_are_refused():
    def boom(host):
        raise OSError("keine Auflösung")

    with pytest.raises(locality.NotLocal, match="nicht auflösbar"):
        locality.ensure_local_url("http://unbekannt.invalid/v1", resolver=boom)


def test_the_judge_model_must_be_named_and_never_abliterated():
    assert locality.ensure_judge_model("review-model") == "review-model"
    for bad in ("", "  ", None, "abl-model", "lab/ABL-MODEL"):
        with pytest.raises(locality.NotLocal):
            locality.ensure_judge_model(bad)
