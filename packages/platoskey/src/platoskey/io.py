"""Atomic save of Key Card + safetensors, and a universal key loader.

Supported inputs to :func:`load_key`:

* ``*.card.json`` (Key Card v0) + its ``.safetensors`` — schema, SHA256 and fixture are verified.
* ``*.safetensors`` with a sibling ``*.card.json`` — delegates to the card path.
* Third-party ``*.safetensors``:
    - ``plato-maps`` (``R`` or ``U``/``Vh``, ``mu_a``, ``mu_b``, ``scale``):
      ``z_B = mu_b + s * R @ (z_A - mu_a)``, ``R`` is ``(d_out, d_in)``.
    - ``nynxz/PlatoKeys`` (``weight``, ``mu_x``, ``mu_y``; ``plato.*`` metadata):
      ``y = mu_y + (x - mu_x) @ weight.T``; ``weight`` is ``(d_out, d_in)`` and already
      includes the global scale, so ``scale`` is *not* applied again.
    - generic alias detection (``W``/``R``/``rotation``/``weight``, ``mu_src``/``mean_x``...).
* Third-party ``*.npz`` (``hanxiao/embedding-compatibility-adapters``: ``R`` ``(d_in, d_out)``,
  ``s``, ``mu_x``, ``mu_y``; ``norm(mu_y + s * (norm(z) - mu_x) @ R)``), always
  loaded with ``allow_pickle=False``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .math_ops import (
    FixtureCheck,
    apply_transform,
    input_dim,
    make_fixture,
    verify_fixture,
)
from .schema import SCHEMA_VERSION, assert_valid_card, validate_card

CANONICAL = ("W", "mu_src", "mu_tgt", "scale", "bias")


class KeyLoadError(ValueError):
    pass


class KeyVerificationError(ValueError):
    pass


# ---------------------------------------------------------------------------
# atomic helpers
# ---------------------------------------------------------------------------

def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=False, allow_nan=False) + "\n").encode())


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_path_for(weights_path: str | os.PathLike) -> Path:
    p = Path(weights_path)
    return p.with_name(p.name[: -len(p.suffix)] + ".card.json") if p.suffix else p.with_name(p.name + ".card.json")


def weights_path_for(card_path: str | os.PathLike) -> Path:
    p = Path(card_path)
    if not p.name.endswith(".card.json"):
        raise KeyLoadError(f"card file must end with .card.json: {p}")
    return p.with_name(p.name[: -len(".card.json")] + ".safetensors")


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------

def _canonical_safetensors(blob: bytes) -> bytes:
    """Sort the header's metadata map, which safetensors writes in arbitrary order.

    Without this the same tensors can serialise to different bytes, and so to different
    SHA-256s, from one call to the next. Tensor entries and data are left untouched.
    """
    n = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8:8 + n])
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    if len(text) > n:
        raise ValueError("cannot canonicalise safetensors header")
    return blob[:8] + text.ljust(n, b" ") + blob[8 + n:]


def save_key(
    path_safetensors: str | os.PathLike,
    path_card_json: str | os.PathLike,
    tensors: Mapping[str, np.ndarray],
    card_dict: dict,
    fixture_seed: int = 1337,
) -> dict:
    """Write float32 tensors + Key Card atomically. Returns the final (validated) card.

    Fills ``transform.artifact_sha256``, ``tensor_format``, ``tensor_names`` (if absent) and
    ``fixture`` (computed from the float32 tensors exactly as stored).
    """
    from safetensors.numpy import save as st_save

    card = copy.deepcopy(card_dict)
    card.setdefault("schema_version", SCHEMA_VERSION)
    tr = card.setdefault("transform", {})
    names: dict[str, str] = dict(tr.get("tensor_names") or {r: r for r in tensors})
    stored = {names.get(role, role): np.ascontiguousarray(np.asarray(t, dtype=np.float32)) for role, t in tensors.items()}
    canonical_f32 = {role: stored[names.get(role, role)] for role in tensors}

    orientation = tr.get("matrix_orientation", "row_vector_xW")
    tr["matrix_orientation"] = orientation
    tr["tensor_format"] = "safetensors"
    tr["tensor_names"] = {role: names.get(role, role) for role in tensors}
    tr["fixture"] = make_fixture(
        input_dim(canonical_f32, orientation), canonical_f32, tr["apply_order"],
        seed=fixture_seed, matrix_orientation=orientation,
    )
    metadata = {"platoskey_card_id": str(card.get("id", "")), "schema_version": SCHEMA_VERSION}
    blob = _canonical_safetensors(st_save(stored, metadata=metadata))
    tr["artifact_sha256"] = hashlib.sha256(blob).hexdigest()
    if not tr.get("artifact_url"):
        tr["artifact_url"] = Path(path_safetensors).name
    assert_valid_card(card)
    atomic_write_bytes(path_safetensors, blob)
    atomic_write_json(path_card_json, card)
    return card


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------

@dataclass
class LoadedKey:
    tensors: dict[str, np.ndarray]
    apply_order: list[str]
    matrix_orientation: str
    source_format: str
    path: str
    card: dict | None = None
    fixture_check: FixtureCheck | None = None
    sha256_ok: bool | None = None
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return bool(self.fixture_check) and self.sha256_ok is not False

    @property
    def d_in(self) -> int:
        return input_dim(self.tensors, self.matrix_orientation)

    def apply(self, X) -> np.ndarray:
        return apply_transform(X, self.tensors, self.apply_order, self.matrix_orientation)


_ALIASES = {
    "W": ["W", "w", "R", "rotation", "rot", "weight", "weights", "linear.weight", "proj.weight", "matrix", "map", "M"],
    "mu_src": ["mu_src", "mean_x", "mu_x", "mu_a", "src_mean", "source_mean", "mean_src", "x_mean", "mean_a"],
    "mu_tgt": ["mu_tgt", "mean_y", "mu_y", "mu_b", "tgt_mean", "target_mean", "mean_tgt", "y_mean", "mean_b"],
    "scale": ["scale", "s", "scaling"],
    "bias": ["bias", "b", "linear.bias", "proj.bias", "intercept"],
}
_COL_MAJOR_NAMES = {"weight", "weights", "linear.weight", "proj.weight"}  # torch F.linear layout (d_out, d_in)


def _pick(raw: Mapping[str, np.ndarray], role: str) -> tuple[str | None, np.ndarray | None]:
    for alias in _ALIASES[role]:  # exact names first, in priority order
        if alias in raw:
            return alias, raw[alias]
    lower = {k.lower(): k for k in raw}
    for alias in _ALIASES[role]:  # then case-insensitive, multi-char names only
        if len(alias) > 1 and alias.lower() in lower:
            k = lower[alias.lower()]
            return k, raw[k]
    return None, None


def _infer_orientation(W: np.ndarray, w_name: str, mu_src, mu_tgt, default: str) -> str:
    d_in = mu_src.shape[-1] if mu_src is not None else None
    d_out = mu_tgt.shape[-1] if mu_tgt is not None else None
    if W.shape[0] != W.shape[1]:
        if d_in is not None:
            if W.shape[0] == d_in and W.shape[1] != d_in:
                return "row_vector_xW"
            if W.shape[1] == d_in and W.shape[0] != d_in:
                return "col_vector_Wx"
        if d_out is not None:
            if W.shape[1] == d_out and W.shape[0] != d_out:
                return "row_vector_xW"
            if W.shape[0] == d_out and W.shape[1] != d_out:
                return "col_vector_Wx"
    if w_name in _COL_MAJOR_NAMES:
        return "col_vector_Wx"
    return default


def _assemble_third_party(
    raw: dict[str, np.ndarray],
    metadata: dict,
    path: Path,
    fmt_hint: str,
    matrix_orientation: str | None,
    apply_order: list[str] | None,
    normalize_src: bool | None,
    normalize_out: bool | None,
) -> LoadedKey:
    warnings: list[str] = []
    keys = set(raw)
    tensors: dict[str, np.ndarray] = {}
    default_orient = "row_vector_xW"
    include_scale = True

    if fmt_hint == "npz" and {"R", "mu_x", "mu_y"} <= keys:
        source_format = "hanxiao_npz"
        tensors = {"W": raw["R"], "mu_src": raw["mu_x"], "mu_tgt": raw["mu_y"]}
        if "s" in raw:
            tensors["scale"] = raw["s"].reshape(-1)
        default_orient = "row_vector_xW"
        norm_in_default, norm_out_default = True, True
        if "kind" in raw:
            metadata = {**metadata, "kind": str(np.asarray(raw["kind"]).reshape(-1)[0])}
    elif metadata.get("format") == "plato-maps" or ({"mu_a", "mu_b"} <= keys and ("R" in keys or {"U", "Vh"} <= keys)):
        source_format = "plato_maps"
        R = raw["R"] if "R" in raw else raw["U"].astype(np.float64) @ raw["Vh"].astype(np.float64)
        tensors = {"W": R, "mu_src": raw["mu_a"], "mu_tgt": raw["mu_b"]}
        if "scale" in raw:
            tensors["scale"] = raw["scale"].reshape(-1)
        default_orient = "col_vector_Wx"
        norm_in_default = norm_out_default = False
    elif any(k.startswith("plato.") for k in metadata) or {"weight", "mu_x", "mu_y"} <= keys:
        source_format = "nynxz_platokeys"
        W = raw.get("weight")
        if W is None:
            raise KeyLoadError(f"{path}: nynxz-style key without a 'weight' tensor")
        if W.ndim != 2:
            raise KeyLoadError(f"{path}: multi-layer stacked key (weight ndim={W.ndim}) is not a single linear map; unsupported by Key Card v0 apply")
        tensors = {"W": W, "mu_src": raw["mu_x"], "mu_tgt": raw["mu_y"]}
        include_scale = False  # weight already includes scale (format.py: weight_includes_scale)
        if "scale" in raw:
            warnings.append("nynxz 'scale' tensor is diagnostic only (already baked into 'weight'); not applied")
        default_orient = "col_vector_Wx"
        norm_in_default = norm_out_default = False
        method = metadata.get("plato.method", "")
        extra = sorted(k for k in keys if k not in {"weight", "mu_x", "mu_y", "scale", "source_token_rms", "target_token_rms"})
        if extra or method == "basis_attention":
            warnings.append(f"extra tensors {extra} (method={method!r}) are ignored; only the linear part is applied")
        if metadata.get("plato.source_layer_norm") == "true" or metadata.get("plato.target_layer_norm") == "true":
            warnings.append("key expects layer-normed hidden states (plato.*_layer_norm=true); apply the norm before/after this map")
    else:
        source_format = "generic_" + fmt_hint
        for role in CANONICAL:
            name, arr = _pick(raw, role)
            if arr is not None:
                tensors[role] = arr
                metadata = {**metadata, f"_name_{role}": name}
        if "W" not in tensors:
            raise KeyLoadError(f"{path}: could not find a matrix tensor among {sorted(keys)}")
        norm_in_default = norm_out_default = False
        if tensors["W"].ndim != 2:
            raise KeyLoadError(f"{path}: W must be 2D, got {tensors['W'].shape}")
        default_orient = _infer_orientation(tensors["W"], metadata.get("_name_W", ""), tensors.get("mu_src"), tensors.get("mu_tgt"), "row_vector_xW")

    tensors = {k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()}
    for k in ("mu_src", "mu_tgt", "bias"):
        if k in tensors and tensors[k].ndim != 1:
            raise KeyLoadError(f"{path}: {k} has shape {tensors[k].shape}; only 1D supported")
    orient = matrix_orientation or default_orient
    if apply_order is None:
        nin = norm_in_default if normalize_src is None else normalize_src
        nout = norm_out_default if normalize_out is None else normalize_out
        apply_order = []
        if nin:
            apply_order.append("l2_normalize_src")
        if "mu_src" in tensors:
            apply_order.append("center_src")
        apply_order.append("matmul_W")
        if include_scale and "scale" in tensors:
            apply_order.append("scale")
        if "bias" in tensors:
            apply_order.append("add_bias")
        if "mu_tgt" in tensors:
            apply_order.append("add_mu_tgt")
        if nout:
            apply_order.append("l2_normalize_out")
    if not include_scale:
        tensors.pop("scale", None)
    # shape sanity: a probe through the pipeline must not error
    try:
        apply_transform(np.zeros(input_dim(tensors, orient)), tensors, apply_order, orient)
    except (KeyError, ValueError) as e:
        raise KeyLoadError(f"{path}: inconsistent key ({source_format}, {orient}): {e}") from e
    warnings.append("third-party key: no Key Card fixture, numerical behaviour unverified")
    return LoadedKey(
        tensors=tensors, apply_order=list(apply_order), matrix_orientation=orient,
        source_format=source_format, path=str(path), metadata=metadata, warnings=warnings,
    )


def _read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    from safetensors import safe_open

    out: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(path), framework="numpy") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                out[k] = f.get_tensor(k)
    except Exception as e:  # bf16 etc. can't go to numpy directly
        try:
            import torch  # noqa: F401
            from safetensors import safe_open as so

            with so(str(path), framework="pt") as f:
                meta = dict(f.metadata() or {})
                for k in f.keys():
                    out[k] = f.get_tensor(k).float().numpy()
        except ImportError:
            raise KeyLoadError(f"{path}: cannot read safetensors ({e})") from e
    return out, meta


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except ValueError as e:
        if "pickle" in str(e).lower():
            raise KeyLoadError(f"{path}: refusing to load pickled object arrays (allow_pickle=False)") from e
        raise KeyLoadError(f"{path}: {e}") from e


def load_card(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return json.load(f)


def _resolve_weights(card: dict, card_path: Path) -> Path:
    url = (card.get("transform") or {}).get("artifact_url")
    if url and "://" not in url:
        cand = (card_path.parent / url)
        if cand.exists():
            return cand
    return weights_path_for(card_path)


def _load_from_card(card_path: Path, verify: bool) -> LoadedKey:
    card = load_card(card_path)
    errors = validate_card(card)
    if errors:
        raise KeyVerificationError(f"{card_path}: schema errors: {errors}")
    tr = card["transform"]
    if tr.get("tensor_format", "safetensors") != "safetensors":
        raise KeyLoadError(f"{card_path}: tensor_format {tr.get('tensor_format')!r} not loadable from a card")
    wpath = _resolve_weights(card, card_path)
    if not wpath.exists():
        raise KeyLoadError(f"{card_path}: weights file not found at {wpath}")
    sha_ok = None
    if tr.get("artifact_sha256"):
        sha_ok = sha256_file(wpath) == tr["artifact_sha256"]
    raw, meta = _read_safetensors(wpath)
    names = tr.get("tensor_names") or {k: k for k in raw}
    tensors = {}
    for role, stored in names.items():
        if stored not in raw:
            raise KeyLoadError(f"{wpath}: tensor {stored!r} (role {role}) missing")
        tensors[role] = raw[stored]
    orient = tr.get("matrix_orientation", "row_vector_xW")
    fixture = tr.get("fixture")
    check = verify_fixture(tensors, tr["apply_order"], fixture, orient) if fixture else FixtureCheck(False, None, "card has no fixture")
    key = LoadedKey(
        tensors={k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()},
        apply_order=list(tr["apply_order"]), matrix_orientation=orient, source_format="key_card",
        path=str(card_path), card=card, fixture_check=check, sha256_ok=sha_ok, metadata=meta,
    )
    if verify:
        if sha_ok is False:
            raise KeyVerificationError(f"{wpath}: SHA256 mismatch with card artifact_sha256")
        if not check:
            raise KeyVerificationError(f"{card_path}: fixture check failed: {check.message}")
    return key


def load_key(
    card_or_weights_path: str | os.PathLike,
    verify: bool = True,
    matrix_orientation: str | None = None,
    apply_order: list[str] | None = None,
    normalize_src: bool | None = None,
    normalize_out: bool | None = None,
) -> LoadedKey:
    """Load any supported key. Key Cards are verified (schema, SHA256, fixture) unless ``verify=False``.

    For third-party files the overrides (``matrix_orientation``, ``apply_order``,
    ``normalize_src``/``normalize_out``) replace the detected conventions.
    """
    p = Path(card_or_weights_path)
    if not p.exists():
        raise KeyLoadError(f"no such file: {p}")
    if p.name.endswith(".card.json"):
        return _load_from_card(p, verify)
    if p.suffix == ".safetensors":
        sib = card_path_for(p)
        if sib.exists():
            return _load_from_card(sib, verify)
        raw, meta = _read_safetensors(p)
        return _assemble_third_party(raw, meta, p, "safetensors", matrix_orientation, apply_order, normalize_src, normalize_out)
    if p.suffix == ".npz":
        raw = _read_npz(p)
        return _assemble_third_party(raw, {}, p, "npz", matrix_orientation, apply_order, normalize_src, normalize_out)
    raise KeyLoadError(f"unsupported key file type: {p.name}")


def verify_card_file(card_path: str | os.PathLike) -> dict:
    """Full verification report for a card (never raises on verification failure)."""
    card_path = Path(card_path)
    report: dict[str, Any] = {"card": str(card_path), "schema_errors": [], "sha256_ok": None,
                              "fixture_ok": None, "fixture_message": None, "ok": False}
    try:
        card = load_card(card_path)
    except (OSError, json.JSONDecodeError) as e:
        report["schema_errors"] = [f"unreadable: {e}"]
        return report
    report["id"] = card.get("id") if isinstance(card, dict) else None
    report["schema_errors"] = validate_card(card)
    if report["schema_errors"]:
        return report
    try:
        key = _load_from_card(card_path, verify=False)
    except KeyLoadError as e:
        tr = card["transform"]
        report["weights_error"] = str(e)
        report["ok"] = tr.get("tensor_format") == "external_none"
        return report
    report["sha256_ok"] = key.sha256_ok
    report["fixture_ok"] = bool(key.fixture_check)
    report["fixture_message"] = key.fixture_check.message if key.fixture_check else None
    report["fixture_max_abs_err"] = key.fixture_check.max_abs_err if key.fixture_check else None
    report["ok"] = key.sha256_ok is not False and bool(key.fixture_check)
    return report
