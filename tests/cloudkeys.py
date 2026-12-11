"""No real cloud key in a test run (DESIGN.md (i), AP-16 acceptance: checked when the tests start).

The escalation tests talk to ``tests/stubs/cloud_stub.py`` and to nothing else. A real provider key in the environment
of the test process would be one typo away from a real call, so the run starts by removing every variable that looks
like a cloud provider credential from ``os.environ`` (names are reported, values never) and then checks that none is
left. ``tests/test_escalation_environment.py`` asserts the same again from inside the run.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from typing import Final

_PROVIDERS: Final = (
    "ANTHROPIC|OPENAI|AZURE|GEMINI|GOOGLE|VERTEX|MISTRAL|COHERE|GROQ|TOGETHER|OPENROUTER|DEEPSEEK|XAI|GROK|PERPLEXITY|"
    "FIREWORKS|REPLICATE|HUGGINGFACE|HF|BEDROCK|AWS|AI21|NVIDIA|CEREBRAS|SAMBANOVA|LITELLM"
)
_CREDENTIAL: Final = "KEY|TOKEN|SECRET|CREDENTIAL|CREDENTIALS|PASSWORD"
#: ``ANTHROPIC_API_KEY``, ``AZURE_OPENAI_API_KEY``, ``AWS_SECRET_ACCESS_KEY``, ``HF_TOKEN``, ``GOOGLE_APPLICATION_CREDENTIALS`` ...
CLOUD_KEY_NAME: Final = re.compile(rf"^(?:{_PROVIDERS})(?:_[A-Z0-9]+)*_(?:{_CREDENTIAL})(?:_[A-Z0-9]+)*$|^(?:{_PROVIDERS})_(?:{_CREDENTIAL})$")


def cloud_key_names(environ: MutableMapping[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    return sorted(name for name in env if CLOUD_KEY_NAME.match(name.upper()) and env[name])


def scrub(environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Remove every cloud credential variable. Returns the names that were removed."""
    env = os.environ if environ is None else environ
    removed = cloud_key_names(env)
    for name in removed:
        del env[name]
    leftover = cloud_key_names(env)
    if leftover:  # cannot happen with a plain mapping; the check is the point
        raise RuntimeError("cloud credential variables remain in the test environment: " + ", ".join(leftover))
    return removed
