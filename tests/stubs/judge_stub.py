"""Judge stub: a local chat endpoint that answers the carrying-entity test (``gateway/stages/pseudo/essential.py``).

It stands in for the local model (LiteLLM role ``gpu-a``) and speaks the OpenAI chat format with a structured
answer. **It is a stand-in, not a model:** its answers are fixed by markers in the task text, so tests can force every
branch of the guard. Nothing about it measures the quality of a real model.

Markers in the task text (``aufgabe``):

==================  =====================================================================================
(none)              ``carrying: false``, confidence 0.95: the names are props
``JUDGE:carrying``  ``carrying: true``, confidence 0.95, every entity listed as carrying
``JUDGE:partial``   ``carrying: true``, only the first entity listed as carrying
``JUDGE:uncertain`` ``carrying: false`` but confidence 0.4
``JUDGE:identify``  ``carrying: false``, confidence 0.95, ``identifying: true``
``JUDGE:garbage``   HTTP 200 with an answer that is not the structured JSON
``JUDGE:down``      HTTP 503
``JUDGE:rst``       TCP reset
==================  =====================================================================================

Every request is recorded; ``requests[i].json`` shows what the gateway asked (the tests check that there is no token
limit in it and that the structured-output schema is attached).
"""

from __future__ import annotations

import json
from typing import Any

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub


class JudgeHandler(StubHandler):
    stub: "JudgeStub"

    def do_POST(self) -> None:
        body_bytes = self.read_body()
        self.record(body_bytes)
        try:
            if self.path.split("?")[0] != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "judge stub: not found"}})
                return
            try:
                body = json.loads(body_bytes)
                question = json.loads(body["messages"][-1]["content"])
                task = str(question.get("aufgabe", ""))
                entities = question.get("entitaeten", [])
            except (ValueError, KeyError, IndexError, TypeError):
                self.send_json(400, {"error": {"message": "judge stub: bad request"}})
                return
            self._answer(task, entities)
        except ClientGone:
            self.close_connection = True

    def _answer(self, task: str, entities: list[dict[str, Any]]) -> None:
        if "JUDGE:down" in task:
            self.send_json(503, {"error": {"message": "judge stub: down"}})
            return
        if "JUDGE:rst" in task:
            self.rst_close()
            return
        indices = [e.get("nr") for e in entities if isinstance(e.get("nr"), int)]
        verdict: dict[str, Any] = {"carrying": False, "confidence": 0.95, "entity_indices": [], "identifying": False}
        if "JUDGE:carrying" in task:
            verdict.update(carrying=True, entity_indices=indices)
        elif "JUDGE:partial" in task:
            verdict.update(carrying=True, entity_indices=indices[:1])
        elif "JUDGE:uncertain" in task:
            verdict.update(confidence=0.4)
        elif "JUDGE:identify" in task:
            verdict.update(identifying=True)
        content: Any = "ich weiß es nicht" if "JUDGE:garbage" in task else json.dumps(verdict)
        self.send_json(
            200,
            {
                "id": "chatcmpl-judge-stub",
                "object": "chat.completion",
                "created": 0,
                "model": "judge-stub",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


class JudgeStub(ThreadedStub):
    handler_cls = JudgeHandler
