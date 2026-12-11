"""Local-only chat client for the GEPA pilot (docs/gepa-pilot.md, sections 3 and 6).

Everything GEPA says to a model goes through :class:`LocalChat`: the task model (the system under optimisation) and the
reflection model (the one that proposes new texts). Both are local models behind LiteLLM. Rules this module enforces:

* **No cloud.** The model name must be on the allow-list of the configuration, must not carry a cloud provider prefix, and the
  target must be ``http`` on a private address or a cluster-internal name. A request to anything else is refused before it is
  built. There is no switch to relax this.
* **No limits in the data path.** No token limit in any request body (``preflight.assert_no_caps``), no read time limit
  (only the connection set-up has one, as in ``eval/run_arm.py``). Answers are streamed so that a long reasoning phase
  never looks like a silent connection.
* **A transport error is never a score.** Every way of not getting a finished answer raises :class:`TransportError`; the
  adapters let it pass through and the run stops (GEPA keeps its state in the run directory and resumes).
* **Nothing about content is logged.** Only counters (calls, tokens) are kept.

The reserved ports of the eval proxies are refused by ``run_arm.Target.parse``, which is used here.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval import preflight
from eval.run_arm import Target, _Connection

#: Provider prefixes of LiteLLM model names that mean "leaves the machine". A local name never starts with one of them.
CLOUD_PREFIXES = (
    "openai/", "azure/", "anthropic/", "gemini/", "vertex_ai/", "bedrock/", "cohere/", "mistral/", "groq/", "xai/",
    "openrouter/", "together_ai/", "deepseek/", "perplexity/", "fireworks_ai/", "ollama_cloud/", "huggingface/", "replicate/",
)
#: Host suffixes that stay inside the cluster or the local network.
LOCAL_SUFFIXES = (".local", ".lan", ".svc", ".cluster.local", ".internal", ".home.arpa")
RETRY_STATUS = (502, 503, 504)
RETRIES = 3


class RefusedTarget(ValueError):
    """The model or the endpoint is not local (or is a reserved port); nothing was sent."""


class TransportError(RuntimeError):
    """No finished answer (connection, HTTP status, broken stream). Never to be scored as a wrong answer."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def assert_local_model(model: str, allowed: Sequence[str]) -> str:
    """The model name if it is on the allow-list and not a cloud name, otherwise :class:`RefusedTarget`."""
    name = (model or "").strip()
    if not name:
        raise RefusedTarget("no model name")
    if not allowed:
        raise RefusedTarget("the allow-list of local models is empty; cloud escalation is refused by default")
    lowered = name.lower()
    if any(lowered.startswith(prefix) for prefix in CLOUD_PREFIXES) or "cloud" in lowered:
        raise RefusedTarget(f"model {name!r} looks like a cloud model")
    if name not in allowed:
        raise RefusedTarget(f"model {name!r} is not on the allow-list of local models")
    return name


def assert_local_url(url: str) -> Target:
    """Parse ``url`` with the harness rules (http only, reserved ports refused) and require a local or cluster host."""
    try:
        target = Target.parse(url)
    except ValueError as exc:
        raise RefusedTarget(str(exc)) from exc
    host = target.host.lower()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        local = host == "localhost" or "." not in host or host.endswith(LOCAL_SUFFIXES)
    else:
        local = address.is_private or address.is_loopback or address.is_link_local
    if not local:
        raise RefusedTarget(f"host {target.host!r} is neither a private address nor a cluster-internal name")
    return target


def read_key(path: str | Path | None) -> str:
    """Key from a file outside the repository (``~/.config/harness-gateway/secrets/...``). Never printed, never logged."""
    if not path:
        return "none"
    return Path(path).expanduser().read_text(encoding="utf-8").strip()


@dataclass
class ChatResult:
    message: dict[str, Any]
    finish: str
    usage: dict[str, Any]
    seconds: float


@dataclass
class Counters:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usage: Mapping[str, Any]) -> None:
        with self.lock:
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)


class LocalChat:
    """One local model behind LiteLLM. ``__call__`` makes it a GEPA ``LanguageModel`` (``str | messages -> str``)."""

    def __init__(self, url: str, model: str, allowed_models: Sequence[str], key: str = "none",
                 extra: Mapping[str, Any] | None = None, temperature: float | None = 0.0,
                 headers: Mapping[str, str] | None = None) -> None:
        self.target = assert_local_url(url)
        self.model = assert_local_model(model, allowed_models)
        self._key = key
        self._extra = dict(extra or {})
        self._temperature = temperature
        self._headers = dict(headers or {})
        self.counters = Counters()

    # ------------------------------------------------------------------ request

    def build_body(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": list(messages), "stream": True,
                                "stream_options": {"include_usage": True}}
        if self._temperature is not None:
            body["temperature"] = self._temperature
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = "auto"
        body.update(self._extra)
        preflight.assert_no_caps(body)
        return body

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> ChatResult:
        body = self.build_body(messages, tools)
        last: TransportError | None = None
        for attempt in range(RETRIES):
            try:
                return self._once(body)
            except TransportError as exc:
                last = exc
                if exc.kind not in {"connect_or_send", *(f"http_{s}" for s in RETRY_STATUS)}:
                    raise
                time.sleep(2.0 * (attempt + 1))
        assert last is not None
        raise last

    def _once(self, body: dict[str, Any]) -> ChatResult:
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self._key, **self._headers}
        t0 = time.time()
        conn = _Connection(self.target.host, self.target.port)
        try:
            try:
                conn.request("POST", self.target.base_path + "/v1/chat/completions", body=json.dumps(body).encode("utf-8"),
                             headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise TransportError("connect_or_send", type(exc).__name__) from exc
            if resp.status != 200:
                raise TransportError(f"http_{resp.status}")
            content: list[str] = []
            calls: dict[int, dict[str, Any]] = {}
            finish: str | None = None
            usage: dict[str, Any] = {}
            try:
                for raw in iter(resp.readline, b""):
                    line = raw.strip()
                    if not line.startswith(b"data:") or line == b"data: [DONE]":
                        continue
                    event = json.loads(line[5:])
                    if event.get("error"):
                        raise TransportError("stream_error")
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            content.append(delta["content"])
                        for piece in delta.get("tool_calls") or []:
                            slot = calls.setdefault(piece.get("index", 0), {"id": "", "type": "function",
                                                                            "function": {"name": "", "arguments": ""}})
                            slot["id"] = piece.get("id") or slot["id"]
                            function = piece.get("function") or {}
                            slot["function"]["name"] += function.get("name") or ""
                            slot["function"]["arguments"] += function.get("arguments") or ""
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
            except (OSError, http.client.HTTPException) as exc:
                raise TransportError("stream_aborted", type(exc).__name__) from exc
            except ValueError as exc:
                raise TransportError("stream_garbled") from exc
            if finish is None:
                raise TransportError("no_finish_reason")
            if finish == "length":
                raise TransportError("finish_length")  # cut short by the server: not an answer, never a wrong answer
        finally:
            conn.close()
        message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        self.counters.add(usage)
        return ChatResult(message, finish, usage, round(time.time() - t0, 1))

    # ------------------------------------------------------------------ GEPA LanguageModel

    def __call__(self, prompt: str | Sequence[Mapping[str, Any]]) -> str:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
        return self.chat(messages).message.get("content") or ""
