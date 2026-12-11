"""Router v0 (K3, AP-12): hard rules, dominance table, stickiness, shadow protocol.

``features`` reads structure only, ``rules`` decides, ``dominance`` holds the evidence,
``shadow`` is the stage that the transport core calls. Nothing here changes a model name:
GPU-B stays the incumbent until a row of ``dominance.yaml`` proves non-inferiority.
"""
