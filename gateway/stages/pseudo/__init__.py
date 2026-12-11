"""Pseudonymiser (K8): replace personal data before a cloud escalation, translate the answer back.

``mask.PseudoStage`` is the entry point for the transport core; ``mapping`` holds the session table,
``surrogates`` the replacement values, ``unmask`` the back-translation (also for streams and tool
arguments). DESIGN.md (f); the guard that decides whether an escalation may happen at all is AP-16.
"""

from gateway.stages.pseudo.mask import (
    DetectorPiiClient,
    HttpPiiClient,
    PiiClient,
    PiiUnavailable,
    Prepared,
    PseudoError,
    PseudoStage,
)
from gateway.stages.pseudo.unmask import (
    ChatStreamUnmasker,
    TextUnmasker,
    UnmaskIndex,
    UnmaskStats,
)

__all__ = [
    "ChatStreamUnmasker",
    "DetectorPiiClient",
    "HttpPiiClient",
    "PiiClient",
    "PiiUnavailable",
    "Prepared",
    "PseudoError",
    "PseudoStage",
    "TextUnmasker",
    "UnmaskIndex",
    "UnmaskStats",
]
