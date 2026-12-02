"""
One place that decides which compute device everything runs on.

Imported by build_indexes.py, retrieval.py, generate.py and verify.py so the
embedder, the reranker, the generator and the NLI model all land on the same
hardware. Without this they can silently end up split -- generator on the GPU,
NLI on the CPU -- and a run takes far longer than it should for no visible
reason.

On an Apple Silicon Mac (M1/M2/M3/M4) this returns "mps", the Metal backend,
which uses the GPU cores in the chip.
"""

from __future__ import annotations

import os


def pick_device(override: str | None = None) -> str:
    """
    Return "mps", "cuda" or "cpu".

    Set the environment variable CITFID_DEVICE to force a choice, which is
    useful when you want to prove a timing difference in a demo:

        CITFID_DEVICE=cpu python src/build_indexes.py
    """
    forced = override or os.environ.get("CITFID_DEVICE")
    if forced:
        return forced

    try:
        import torch
    except ImportError:
        return "cpu"

    # torch.backends.mps exists only on builds compiled with Metal support.
    if getattr(torch.backends, "mps", None) is not None:
        if torch.backends.mps.is_available():
            return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def describe_device() -> str:
    """A human-readable line for logs and for the setup check."""
    dev = pick_device()
    if dev == "mps":
        return "mps (Apple Silicon GPU)"
    if dev == "cuda":
        try:
            import torch
            return f"cuda ({torch.cuda.get_device_name(0)})"
        except Exception:        # noqa: BLE001
            return "cuda"
    return "cpu"
