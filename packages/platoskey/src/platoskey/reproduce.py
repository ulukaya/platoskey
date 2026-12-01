"""Repeat a key's evaluation from its card: the measurement behind ``platoskey reproduce``.

A card written by one of the platoskey harnesses records everything needed to repeat its
held-out test (models and pinned revisions, layers or retrieval direction, dataset hash, seed).
:func:`reproduce_key` re-runs that test for an existing key without fitting anything and
reports whether the measured score lands inside the interval the card claims.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from .hub import attest_safety_check
from .io import LoadedKey, atomic_write_json

# The hub's rule for a card without a confidence interval (web/functions/api/v1/_lib/limits.ts).
ABS_TOLERANCE = 0.02
REL_TOLERANCE = 0.05


class ReproduceError(RuntimeError):
    """The card's evaluation cannot be repeated here (unknown protocol, or different data)."""


def within_card_interval(card: Mapping[str, Any], score: float) -> bool:
    """True when ``score`` is inside the card's 95% interval; without one, within 0.02 or 5% of its score."""
    ev = card["evaluation"]
    claimed, ci = ev.get("score"), ev.get("ci_95")
    if not isinstance(claimed, (int, float)):
        return False
    if ci:
        return min(ci) <= score <= max(ci)
    return abs(score - claimed) <= max(ABS_TOLERANCE, REL_TOLERANCE * abs(claimed))


def reproduce_key(key: LoadedKey, out_dir: str | os.PathLike, *, device: str = "auto", dtype: str = "auto",
                  batch_size: int | None = None, n_boot: int = 2000) -> dict:
    """Re-run the card's held-out test for ``key`` and write ``reproduction.json`` next to the per-example log.

    Refuses cards whose models are not pinned to a commit (:func:`platoskey.hub.attest_safety_check`).
    """
    card = key.card
    if card is None or not key.verified:
        raise ReproduceError("only a verified Key Card can be reproduced (schema, SHA-256 and fixture)")
    attest_safety_check(card)
    track = card.get("track")
    if track == "llm":
        from .evals.llm_factual import evaluate_llm_key

        res = evaluate_llm_key(card, key, out_dir, device=device, dtype=dtype, batch_size=batch_size or 32, n_boot=n_boot)
    elif track == "embeddings":
        from .evals.embeddings_beir import evaluate_embeddings_key

        res = evaluate_embeddings_key(card, key, out_dir, device=device, batch_size=batch_size or 64, n_boot=n_boot)
    else:
        raise ReproduceError(f"no harness can repeat an evaluation on the {track!r} track")
    ev = card["evaluation"]
    report = {
        "card_id": card["id"], "track": track, "harness": res["harness"],
        "score": res["score"], "ci_95": res["ci_95"], "n_eval": res["n_eval"],
        "card_score": ev.get("score"), "card_ci_95": ev.get("ci_95"), "card_n_eval": ev.get("n_eval"),
        "within_interval": within_card_interval(card, res["score"]),
        "artifact_sha256": card["transform"]["artifact_sha256"],
        "log": res["log"], "log_sha256": res["log_sha256"], "details": res.get("details", {}),
    }
    atomic_write_json(Path(out_dir) / "reproduction.json", report)
    return report
