"""Helpers to build Key Card v0 dicts."""

from __future__ import annotations

import datetime as _dt
import math
import re
import subprocess
from pathlib import Path
from typing import Any

from .math_ops import FittedKey
from .schema import SCHEMA_VERSION


def slugify(text: str, max_len: int = 120) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-._")
    s = re.sub(r"-{2,}", "-", s)
    if len(s) < 3:
        s = (s + "-key")[:3] if s else "key"
    return s[:max_len].rstrip("-._")


def endpoint(
    model_id: str,
    dim: int,
    variant: str,
    family: str | None = None,
    **extra: Any,
) -> dict:
    ep = {"model_id": model_id, "family": family or guess_family(model_id), "variant": variant, "dim": int(dim)}
    ep.update({k: v for k, v in extra.items() if v is not None or k in ("revision",)})
    return ep


def guess_family(model_id: str) -> str:
    name = model_id.split("/")[-1].lower()
    for fam in ("qwen3", "qwen2.5", "qwen2", "qwen", "llama", "gemma", "mistral", "phi", "smollm2", "smollm",
                "gpt2", "pythia", "olmo", "e5", "bge", "gte", "nomic", "jina", "minilm", "mpnet", "clip", "siglip"):
        if fam in name:
            return fam
    return name.split("-")[0] or "unknown"


def today() -> str:
    return _dt.date.today().isoformat()


def git_commit(path: str | Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path or Path(__file__).parent,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def clean_number(x: Any) -> float | None:
    """JSON-safe float (NaN/inf -> None)."""
    if x is None:
        return None
    x = float(x)
    return None if (math.isnan(x) or math.isinf(x)) else x


def transform_spec(key: FittedKey) -> dict:
    spec = {
        "method": key.method,
        "apply_order": list(key.apply_order),
        "matrix_orientation": key.matrix_orientation,
        "rank": key.rank,
        "ridge_lambda": key.ridge_lambda,
        "tensor_format": "safetensors",
        "tensor_names": {k: k for k in key.tensors},
    }
    return spec


def build_card(
    *,
    card_id: str,
    track: str,
    status: str,
    title: str,
    direction: str,
    donor: dict,
    recipient: dict,
    key: FittedKey,
    evaluation: dict,
    author: str,
    regime: str | None = None,
    summary: str | None = None,
    calibration: dict | None = None,
    failure_modes: list[str] | None = None,
    notes: str | None = None,
    author_url: str | None = None,
    source_url: str | None = None,
    verified_by: str | None = None,
) -> dict:
    card: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "id": card_id,
        "track": track,
        "status": status,
        "title": title,
    }
    if summary:
        card["summary"] = summary
    card.update({"direction": direction, "regime": regime, "donor": donor, "recipient": recipient,
                 "transform": transform_spec(key)})
    if calibration is not None:
        card["calibration"] = calibration
    ev = dict(evaluation)
    ev["score"] = clean_number(ev.get("score"))
    ev["baselines"] = {k: clean_number(v) for k, v in ev.get("baselines", {}).items()}
    if ev.get("ci_95") is not None:
        lo, hi = (clean_number(v) for v in ev["ci_95"])
        ev["ci_95"] = None if lo is None or hi is None else [lo, hi]
    if "secondary_metrics" in ev:
        ev["secondary_metrics"] = {
            k: (clean_number(v) if isinstance(v, float) else v) for k, v in ev["secondary_metrics"].items()
        }
    ev.setdefault("evaluator_commit", git_commit())
    card["evaluation"] = ev
    if failure_modes is not None:
        card["failure_modes"] = failure_modes
    if notes:
        card["notes"] = notes
    card["attribution"] = {"author": author, "author_url": author_url, "source_url": source_url,
                           "verified_by": verified_by, "date": today()}
    return card
