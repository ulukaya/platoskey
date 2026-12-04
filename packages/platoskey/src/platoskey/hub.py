"""Client for an optional Plato's Key hub: pull, push and attestation safety.

Standard library only for transport (``urllib``); weights are read with ``safetensors``
through :mod:`platoskey.io`, never with pickle.

Security properties this module is responsible for:

* **Tokens stay on their origin.** A token is stored per hub origin in
  ``~/.config/platoskey/credentials.json`` (mode ``0600``) and is attached only to
  requests for that exact origin. API calls never follow redirects, and uploads and
  downloads (which go to other hosts) never carry it.
* **Nothing unverified reaches the cache.** :func:`pull_key` downloads into a temporary
  directory, checks size and SHA-256 while streaming, loads the file with safetensors,
  runs the card's numerical fixture, and only then moves the files into place.
* **One hub cannot answer for another.** The cache is namespaced by hub origin, and a
  cached key is reused only if its weights *and* its card are exactly what the hub
  resolves now. The same weights under a different card are a different key.
* **Nothing unverified leaves the machine.** :func:`push_key` runs the same local
  verification before the first request.
* **Attesting never runs a stranger's code.** :func:`attest_safety_check` refuses cards
  whose models are not pinned to a commit and fixes the loader arguments to
  ``use_safetensors=True, trust_remote_code=False``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from . import io as _io
from .io import KeyVerificationError, LoadedKey, atomic_write_json, load_card, load_key, sha256_file, verify_card_file
from .math_ops import verify_fixture
from .schema import validate_card

DEFAULT_HUB_URL: str | None = None
MAX_ARTIFACT_BYTES = 512 * 1024 * 1024
_CHUNK = 1 << 20

_SLUG_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9-]{0,38})/([a-z0-9][a-z0-9._-]{2,63})$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
_TOKEN_RE = re.compile(r"^plk_[A-Za-z0-9_-]{43}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class HubError(RuntimeError):
    """The hub refused a request, or a response could not be trusted."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class AttestSafetyError(HubError):
    """A card cannot be attested safely (unpinned models or unsafe loader arguments)."""


# ---------------------------------------------------------------------------
# origins and credentials
# ---------------------------------------------------------------------------

def hub_origin(hub_url: str | None = DEFAULT_HUB_URL) -> str:
    """Normalise a hub URL to ``scheme://host[:port]``. HTTPS only, except on loopback."""
    resolved = hub_url if hub_url is not None else os.environ.get("PLATOSKEY_HUB_URL")
    if resolved is None:
        raise HubError("no public hub is configured; pass --hub <https-url> or set PLATOSKEY_HUB_URL")
    parts = urllib.parse.urlsplit(resolved)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("https", "http") or not host:
        raise HubError(f"invalid hub URL: {resolved!r}")
    if parts.username or parts.password:
        raise HubError("hub URL must not contain credentials")
    if parts.scheme == "http" and host not in _LOOPBACK:
        raise HubError("hub URL must use https (plain http is only allowed for localhost)")
    default_port = 443 if parts.scheme == "https" else 80
    port = parts.port or default_port
    netloc = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{netloc}" + ("" if port == default_port else f":{port}")


def credentials_path() -> Path:
    """``~/.config/platoskey/credentials.json`` (directory overridable with PLATOSKEY_CONFIG_DIR)."""
    base = os.environ.get("PLATOSKEY_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".config" / "platoskey") / "credentials.json"


def _read_credentials(path: Path) -> dict[str, Any]:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return {}
    if os.name == "posix" and stat.S_IMODE(st.st_mode) & 0o077:
        raise HubError(f"{path} is readable by other users (mode {stat.S_IMODE(st.st_mode):04o}); run: chmod 600 {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise HubError(f"cannot read {path}: {e}") from e
    return data if isinstance(data, dict) else {}


def save_token(token: str, hub_url: str | None = DEFAULT_HUB_URL) -> Path:
    """Store ``token`` for the origin of ``hub_url`` only. The file is written atomically with mode 0600."""
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        raise HubError("not a platoskey access token (expected plk_ followed by 43 characters)")
    origin = hub_origin(hub_url)
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = _read_credentials(path)
    data[origin] = {"token": token}

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return path


def load_token(hub_url: str | None = DEFAULT_HUB_URL) -> str | None:
    """Return the token saved for exactly this hub origin, or ``None``."""
    entry = _read_credentials(credentials_path()).get(hub_origin(hub_url))
    token = entry.get("token") if isinstance(entry, dict) else None
    return token if isinstance(token, str) and _TOKEN_RE.fullmatch(token) else None


# ---------------------------------------------------------------------------
# transport
# ---------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib forwards the Authorization header across redirects, so API calls never follow one."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


class _HttpsRedirect(urllib.request.HTTPRedirectHandler):
    """Unauthenticated downloads may be redirected (CDNs do), but never down to plain http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        _check_transfer_url(newurl, allow_loopback_http=urllib.parse.urlsplit(req.full_url).scheme == "http")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_api_opener = urllib.request.build_opener(_NoRedirect)
_download_opener = urllib.request.build_opener(_HttpsRedirect)


def _user_agent() -> str:
    from . import __version__

    return f"platoskey/{__version__}"


def _is_loopback(origin: str) -> bool:
    return (urllib.parse.urlsplit(origin).hostname or "") in _LOOPBACK


def _check_transfer_url(url: Any, allow_loopback_http: bool) -> str:
    """Upload and download URLs come from the hub's response; accept https only.

    Plain http is accepted only for a loopback URL while talking to a loopback hub
    (local development and tests).
    """
    parts = urllib.parse.urlsplit(url) if isinstance(url, str) else None
    host = (parts.hostname or "").lower() if parts else ""
    if parts and host and not parts.username and not parts.password:
        if parts.scheme == "https":
            return url
        if parts.scheme == "http" and allow_loopback_http and host in _LOOPBACK:
            return url
    raise HubError(f"refusing transfer URL {url!r}: only https is allowed")


def _api(method: str, origin: str, path: str, body: Mapping[str, Any] | None = None, token: str | None = None) -> dict:
    """One JSON request to ``origin + path``. The token, if any, goes to this origin and nowhere else."""
    headers = {"Accept": "application/json", "User-Agent": _user_agent()}
    data = None
    if body is not None:
        data = json.dumps(body, allow_nan=False).encode()
        headers["Content-Type"] = "application/json"
    elif method != "GET":
        headers["Content-Length"] = "0"
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(origin + path, data=data, method=method, headers=headers)
    try:
        with _api_opener.open(req, timeout=60) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            raise HubError(f"{origin} answered {method} {path} with a redirect; refusing to follow it", status=e.code) from None
        code, message = None, f"{method} {path} failed with HTTP {e.code}"
        try:
            err = json.loads(e.read().decode("utf-8", "replace")).get("error") or {}
            code = err.get("code")
            details = err.get("details") or []
            message = str(err.get("message") or message) + ("".join(f"\n  - {d}" for d in details) if details else "")
        except (ValueError, AttributeError):
            pass
        raise HubError(message, status=e.code, code=code) from None
    except urllib.error.URLError as e:
        raise HubError(f"cannot reach {origin}: {e.reason}") from None
    try:
        out = json.loads(payload)
    except ValueError:
        raise HubError(f"{origin} returned a non-JSON response for {method} {path}") from None
    if not isinstance(out, dict):
        raise HubError(f"{origin} returned an unexpected response for {method} {path}")
    return out


def _download(url: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    """Stream ``url`` to ``dest`` without credentials; fail unless size and SHA-256 match exactly."""
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    h = hashlib.sha256()
    total = 0
    try:
        with _download_opener.open(req, timeout=60) as resp, open(dest, "wb") as f:
            while True:
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_bytes:
                    raise KeyVerificationError(f"download is larger than the {expected_bytes} bytes the hub declared")
                h.update(chunk)
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
    except urllib.error.HTTPError as e:
        raise HubError(f"download failed with HTTP {e.code}", status=e.code) from None
    except urllib.error.URLError as e:
        raise HubError(f"download failed: {e.reason}") from None
    if total != expected_bytes:
        raise KeyVerificationError(f"downloaded {total} bytes but the hub declared {expected_bytes}")
    if h.hexdigest() != expected_sha256:
        raise KeyVerificationError(f"SHA256 mismatch: expected {expected_sha256}, downloaded file has {h.hexdigest()}")


# ---------------------------------------------------------------------------
# pull
# ---------------------------------------------------------------------------

def default_cache_dir() -> Path:
    base = os.environ.get("PLATOSKEY_CACHE_DIR")
    return Path(base) if base else Path.home() / ".cache" / "platoskey" / "keys"


def cache_namespace(hub_url: str | None = DEFAULT_HUB_URL) -> str:
    """Directory name that keeps one hub's cached keys apart from every other hub's."""
    return hashlib.sha256(hub_origin(hub_url).encode()).hexdigest()[:16]


def _canonical_card(card: Any) -> str:
    return json.dumps(card, sort_keys=True, separators=(",", ":"), allow_nan=False)


def pull_key(slug: str, hub_url: str | None = DEFAULT_HUB_URL, cache_dir: str | os.PathLike | None = None) -> LoadedKey:
    """Fetch ``owner/name`` into the cache and return the verified key.

    Resolve metadata, download to a temporary directory, verify SHA-256, load with
    safetensors, run the numerical fixture, then ``os.replace`` the weights and the card
    into ``<cache_dir>/<origin hash>/<owner>/<name>/``. On any failure the cache is left
    untouched.

    ``owner/name`` means something only on the hub that resolved it, so each hub origin
    has its own directory (:func:`cache_namespace`). A cached entry is returned only when
    its weights have the SHA-256 the hub resolves now and its card is the hub's card,
    field for field: the card carries the model revisions and the apply order, so the
    same weights under another card must not be served from cache.
    """
    m = _SLUG_RE.fullmatch(slug)
    if not m:
        raise ValueError(f"invalid key slug {slug!r}; expected owner/name")
    owner, name = m.groups()
    origin = hub_origin(hub_url)

    meta = _api("GET", origin, f"/api/v1/keys/{owner}/{name}")  # public: no token is sent
    sha, size, card = meta.get("artifact_sha256"), meta.get("artifact_bytes"), meta.get("card")
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise HubError("hub response has no valid artifact_sha256")
    if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_ARTIFACT_BYTES:
        raise HubError("hub response has no valid artifact_bytes")
    url = _check_transfer_url(meta.get("download_url"), allow_loopback_http=_is_loopback(origin))
    errors = validate_card(card)
    if errors:
        raise HubError(f"hub returned an invalid Key Card: {errors[:3]}")
    if card["transform"].get("artifact_sha256") != sha:
        raise HubError("hub metadata and Key Card disagree about the artifact SHA256")

    dest = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / cache_namespace(origin) / owner / name
    final_weights, final_card = dest / f"{name}.safetensors", dest / f"{name}.card.json"
    if final_card.exists() and final_weights.exists():
        try:
            cached = load_key(final_card, verify=True)
            if (cached.sha256_ok and cached.card["transform"].get("artifact_sha256") == sha
                    and _canonical_card(cached.card) == _canonical_card(card)):
                return cached
        except (ValueError, OSError):
            pass  # stale or damaged cache entry, or not the card the hub resolves now: fetch it again

    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".pull-", dir=dest))
    try:
        tmp_weights, tmp_card = tmp / final_weights.name, tmp / final_card.name
        _download(url, tmp_weights, size, sha)
        atomic_write_json(tmp_card, card)
        key = load_key(tmp_card, verify=True)  # schema, SHA256 and numerical fixture
        os.replace(tmp_weights, final_weights)
        os.replace(tmp_card, final_card)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    key.path = str(final_card)
    return key


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------

def _hub_name(card: Mapping[str, Any], name: str | None) -> str:
    chosen = name if name is not None else card.get("id")
    if not isinstance(chosen, str) or not _NAME_RE.fullmatch(chosen) or chosen.endswith(".json"):
        raise ValueError(f"invalid key name {chosen!r}: pass name= matching [a-z0-9][a-z0-9._-]{{2,63}}")
    return chosen


def _require_token(hub_url: str | None) -> str:
    token = load_token(hub_url)
    if token is None:
        raise HubError(f"not logged in to {hub_origin(hub_url)}: create a token on its /new page and save it with save_token()")
    return token


def _verify_detached_weights(card: Mapping[str, Any], weights: Path) -> None:
    """SHA-256 and fixture check for a weights file that is not the card's sibling."""
    tr = card["transform"]
    if sha256_file(weights) != tr.get("artifact_sha256"):
        raise KeyVerificationError(f"{weights}: SHA256 does not match the card's artifact_sha256")
    raw, _ = _io._read_safetensors(weights)
    names = tr.get("tensor_names") or {k: k for k in raw}
    missing = [stored for stored in names.values() if stored not in raw]
    if missing:
        raise KeyVerificationError(f"{weights}: tensors {missing} named by the card are missing")
    fixture = tr.get("fixture")
    if not fixture:
        raise KeyVerificationError("card has no fixture")
    check = verify_fixture({role: raw[stored] for role, stored in names.items()}, tr["apply_order"], fixture,
                           tr.get("matrix_orientation", "row_vector_xW"))
    if not check:
        raise KeyVerificationError(f"fixture check failed: {check.message}")


def push_key(card_path: str | os.PathLike, weights_path: str | os.PathLike | None = None,
             hub_url: str | None = DEFAULT_HUB_URL, name: str | None = None) -> dict:
    """Publish a locally verified key: ``POST /keys`` -> presigned ``PUT`` -> ``POST /keys/:id/finalize``.

    The card must have a SHA-256 and a fixture, and both must hold for the weights file
    before anything is sent. Returns the hub's finalize response.
    """
    card_path = Path(card_path)
    report = verify_card_file(card_path)
    if report["schema_errors"]:
        raise KeyVerificationError(f"{card_path}: schema errors: {report['schema_errors']}")
    card = load_card(card_path)
    sha = card["transform"].get("artifact_sha256")
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise KeyVerificationError(f"{card_path}: card has no artifact_sha256")

    sibling = _io._resolve_weights(card, card_path)
    weights = Path(weights_path) if weights_path is not None else sibling
    if not weights.is_file():
        raise HubError(f"weights file not found: {weights}")
    if sibling.exists() and weights.resolve() == sibling.resolve():
        if not (report["ok"] and report["sha256_ok"] is True and report["fixture_ok"] is True):
            raise KeyVerificationError(
                f"{card_path}: local verification failed (sha256_ok={report['sha256_ok']}, fixture: {report['fixture_message']})")
    else:
        _verify_detached_weights(card, weights)

    size = weights.stat().st_size
    if size > MAX_ARTIFACT_BYTES:
        raise HubError(f"{weights} is {size} bytes; the hub hosts at most {MAX_ARTIFACT_BYTES}")
    key_name = _hub_name(card, name)
    origin = hub_origin(hub_url)
    token = _require_token(hub_url)

    # 1. Reserve: the hub validates the card and quota, and returns a presigned upload.
    created = _api("POST", origin, "/api/v1/keys",
                   {"mode": "hosted", "name": key_name, "card": card, "artifact_bytes": size, "artifact_sha256": sha}, token)
    key_id, upload = created.get("id"), created.get("upload")
    if not isinstance(key_id, str) or not _UUID_RE.fullmatch(key_id) or not isinstance(upload, dict):
        raise HubError("hub returned an unexpected response to the push request")

    # 2. Upload straight to storage. This is a different host: the token is not sent.
    url = _check_transfer_url(upload.get("url"), allow_loopback_http=_is_loopback(origin))
    headers = {"User-Agent": _user_agent()}
    for header, value in (upload.get("headers") or {}).items():
        if header.lower() not in ("content-type", "content-length"):
            raise HubError(f"hub asked for an unexpected upload header {header!r}")
        headers[header.title()] = str(value)
    if headers.get("Content-Length", str(size)) != str(size):
        raise HubError("hub signed an upload for a different size than the weights file")
    headers["Content-Length"] = str(size)
    try:
        with open(weights, "rb") as f:
            req = urllib.request.Request(url, data=f, method="PUT", headers=headers)
            with _api_opener.open(req, timeout=600) as resp:
                resp.read()
    except urllib.error.HTTPError as e:
        raise HubError(f"upload failed with HTTP {e.code}", status=e.code) from None
    except urllib.error.URLError as e:
        raise HubError(f"upload failed: {e.reason}") from None

    # 3. Finalize: the hub inspects the uploaded bytes and publishes.
    return _api("POST", origin, f"/api/v1/keys/{key_id}/finalize", None, token)


def push_hf_link(hf_url: str, card_path: str | os.PathLike, hub_url: str | None = DEFAULT_HUB_URL, name: str | None = None) -> dict:
    """Index a ``.safetensors`` file that stays on Hugging Face. The hub pins it to a commit SHA."""
    parts = urllib.parse.urlsplit(hf_url)
    if (parts.scheme != "https" or parts.hostname != "huggingface.co" or parts.port or parts.username or parts.password
            or not re.fullmatch(r"/[^/]+/[^/]+/(?:blob|resolve)/[^/]+/.+\.safetensors", parts.path)):
        raise ValueError("expected https://huggingface.co/<org>/<model>/blob/<revision>/<file>.safetensors")
    card = load_card(card_path)
    errors = validate_card(card)
    if errors:
        raise KeyVerificationError(f"{card_path}: schema errors: {errors}")
    key_name = _hub_name(card, name)
    token = _require_token(hub_url)
    return _api("POST", hub_origin(hub_url), "/api/v1/keys",
                {"mode": "hf_link", "name": key_name, "card": card, "hf_url": hf_url}, token)


# ---------------------------------------------------------------------------
# attest
# ---------------------------------------------------------------------------

def attest_safety_check(card: Mapping[str, Any], loader_kwargs: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Gate for attestation: return the only loader arguments a run may use, or raise.

    Attesting means loading models named by someone else's card. This refuses unless both
    endpoints are pinned to a 40-character commit SHA (branches and tags can be moved
    after the card was published), and it fixes ``use_safetensors=True`` and
    ``trust_remote_code=False``. ``loader_kwargs`` are the caller's extra arguments; any
    attempt to override the fixed ones is an error rather than silently ignored.

    Returns ``{"donor": kwargs, "recipient": kwargs}`` for ``from_pretrained``.
    """
    problems: list[str] = []
    extra = dict(loader_kwargs or {})
    if extra.get("trust_remote_code", False) is not False:
        problems.append("trust_remote_code must be False: attestation never runs code from a model repository")
    if extra.get("use_safetensors", True) is not True:
        problems.append("use_safetensors must be True: pickle checkpoints can execute code when loaded")
    for forbidden in ("revision", "pretrained_model_name_or_path", "code_revision"):
        if forbidden in extra:
            problems.append(f"{forbidden} is taken from the card and cannot be overridden")
    if not isinstance(card, Mapping) or (card.get("transform") or {}).get("tensor_format", "safetensors") != "safetensors":
        problems.append("the key itself must be a safetensors file")

    plan: dict[str, dict[str, Any]] = {}
    for side in ("donor", "recipient"):
        endpoint = card.get(side) if isinstance(card, Mapping) else None
        model_id = endpoint.get("model_id") if isinstance(endpoint, Mapping) else None
        revision = endpoint.get("revision") if isinstance(endpoint, Mapping) else None
        if not isinstance(model_id, str) or not model_id:
            problems.append(f"{side}.model_id is missing")
        if not isinstance(revision, str) or not _COMMIT_RE.fullmatch(revision):
            problems.append(f"{side}.revision must be a 40-character commit SHA, got {revision!r} "
                            "(a missing revision, branch or tag can change after the card was published)")
        plan[side] = {**extra, "pretrained_model_name_or_path": model_id, "revision": revision,
                      "use_safetensors": True, "trust_remote_code": False}
    if problems:
        raise AttestSafetyError("refusing to attest:\n  - " + "\n  - ".join(problems))
    return plan


def submit_attestation(
    slug: str,
    score: float,
    n_eval: int,
    artifact_sha256: str,
    evaluator: str,
    env: Mapping[str, Any] | None = None,
    hub_url: str | None = DEFAULT_HUB_URL,
) -> dict:
    """Submit an independent reproduction attestation to ``POST /api/v1/keys/:owner/:name/attest``."""
    m = _SLUG_RE.fullmatch(slug)
    if not m:
        raise ValueError(f"invalid key slug {slug!r}; expected owner/name")
    if not isinstance(artifact_sha256, str) or not _SHA256_RE.fullmatch(artifact_sha256):
        raise ValueError("artifact_sha256 must be a 64-character lowercase hex SHA-256")
    owner, name = m.groups()
    token = _require_token(hub_url)
    payload = {
        "artifact_sha256": artifact_sha256,
        "score": float(score),
        "n_eval": int(n_eval),
        "evaluator": str(evaluator),
        "env": dict(env or {}),
    }
    return _api("POST", hub_origin(hub_url), f"/api/v1/keys/{owner}/{name}/attest", payload, token)
