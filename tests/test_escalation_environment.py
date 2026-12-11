"""AP-16 acceptance: the tests run only against ``cloud_stub.py``, and no real cloud key exists in the test run (checked at the start)."""

from __future__ import annotations

import pytest

from tests import cloudkeys
from tests.escalation_support import ESCALATE, TOKEN, cloud_requests, post, user


def test_no_cloud_credential_is_in_the_environment_of_this_test_run():
    assert cloudkeys.cloud_key_names() == []


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_API_BASE_KEY", "AZURE_OPENAI_API_KEY", "AZURE_API_KEY", "GEMINI_API_KEY",
        "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "MISTRAL_API_KEY", "AWS_SECRET_ACCESS_KEY", "AWS_ACCESS_KEY_ID_SECRET",
        "HF_TOKEN", "HUGGINGFACE_API_TOKEN", "LITELLM_MASTER_KEY", "COHERE_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY",
    ],
)
def test_the_check_knows_the_usual_provider_variables(name):
    assert cloudkeys.CLOUD_KEY_NAME.match(name)


@pytest.mark.parametrize("name", ["PATH", "HOME", "GATEWAY_STATE_KEY_FILE", "GATEWAY_RESTRICTED_SOURCES_FILE", "PYTHONPATH", "LANG", "OPENAI_BASE_URL"])
def test_and_leaves_ordinary_variables_alone(name):
    assert not cloudkeys.CLOUD_KEY_NAME.match(name)


def test_scrub_removes_the_credentials_and_reports_names_never_values():
    environ = {"ANTHROPIC_API_KEY": "sk-ant-not-a-real-key", "OPENAI_API_KEY": "sk-not-real", "HF_TOKEN": "", "PATH": "/usr/bin"}
    removed = cloudkeys.scrub(environ)
    assert removed == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]  # an empty value is no credential
    assert environ == {"HF_TOKEN": "", "PATH": "/usr/bin"}
    assert all("sk-" not in name for name in removed)


def test_a_credential_that_slips_in_during_the_run_is_noticed():
    environ = {"GROQ_API_KEY": "x"}
    assert cloudkeys.cloud_key_names(environ) == ["GROQ_API_KEY"]


def test_the_cloud_of_these_tests_is_a_stub_on_the_loopback_and_gets_no_key(escalation_gateway, cloud_stub):
    assert cloud_stub.url.startswith("http://127.0.0.1:")
    assert escalation_gateway.settings.upstream_url == cloud_stub.url
    assert escalation_gateway.settings.service_key_secret is None
    assert post(escalation_gateway, user("Formuliere eine Absage an Maria Schneider."), ESCALATE).status_code == 200
    (sent,) = cloud_requests(cloud_stub)
    assert "authorization" not in sent.headers  # neither the client's token nor any key travels towards the cloud
    assert TOKEN not in str(sent.raw_headers) and TOKEN not in sent.body.decode()


def test_the_secret_directory_of_the_tests_is_not_the_users(escalation_gateway):
    assert "harness-gateway/secrets" not in escalation_gateway.settings.secrets_dir
