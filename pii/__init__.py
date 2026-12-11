"""Local PII detection service and its recognizers (DESIGN.md (f), AP-14).

Runs as its own process, separate from the gateway process. Nothing in this package opens
a network connection to the outside, loads a model from a remote hub, or logs text.
"""
