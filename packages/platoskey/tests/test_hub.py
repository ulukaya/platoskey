"""Offline tests for platoskey.hub.

The hub and the storage host are real HTTP servers on loopback ports, so the client's
actual urllib code paths (headers, redirects, streaming) are exercised. The two servers
have different ports and therefore different origins, which is what the token-isolation
tests rely on. No request leaves the machine.
"""

import hashlib
import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from platoskey import hub
from platoskey import math_ops as M
from platoskey.cards import build_card, endpoint
from platoskey.io import KeyVerificationError, save_key

TOKEN = "plk_" + "A" * 43
OTHER_TOKEN = "plk_" + "B" * 43
COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
KEY_ID = "123e4567-e89b-42d3-a456-426614174000"


# --------------------------------------------------------------------------- fixtures

class Server:
    """Loopback HTTP server. ``routes[(method, path)] = fn(request) -> (status, headers, body)``."""

    def __init__(self):
        self.requests: list[dict] = []
        self.routes: dict[tuple[str, str], object] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                request = {"method": self.command, "path": self.path, "body": self.rfile.read(length),
                           "headers": {k.lower(): v for k, v in self.headers.items()}}
                outer.requests.append(request)
                route = outer.routes.get((self.command, self.path.split("?")[0]))
                status, headers, body = route(request) if route else (404, {}, b'{"error":{"code":"not_found","message":"no route"}}')
                if isinstance(body, (dict, list)):
                    body = json.dumps(body).encode()
                    headers = {"Content-Type": "application/json", **headers}
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_DELETE = _serve

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def json(self, method, path, payload, status=200):
        self.routes[(method, path)] = lambda request: (status, {}, payload)

    def saw(self, method, path):
        return [r for r in self.requests if r["method"] == method and r["path"].split("?")[0] == path]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def hub_server():
    server = Server()
    yield server
    server.close()


@pytest.fixture
def storage():
    server = Server()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Credentials and cache live under tmp_path; a stray proxy setting cannot reroute loopback."""
    monkeypatch.setenv("PLATOSKEY_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PLATOSKEY_CACHE_DIR", str(tmp_path / "default-cache"))
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


def make_key(directory: Path, name: str = "tiny-key", revision_a=COMMIT_A, revision_b=COMMIT_B):
    """A real key written by save_key: (card_path, weights_path, card)."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    X = rng.standard_normal((80, 6))
    Y = X @ rng.standard_normal((6, 4)) + 0.01 * rng.standard_normal((80, 4))
    key = M.fit_orthogonal_procrustes(X, Y)
    card = build_card(
        card_id=name, track="embeddings", status="author_reported", title="tiny test key",
        direction="query_to_old_index",
        donor=endpoint("org/donor", 6, "embedding", revision=revision_a),
        recipient=endpoint("org/recipient", 4, "embedding", revision=revision_b), key=key,
        evaluation={"dataset_id": "synthetic", "primary_metric": "cosine", "score": 0.9, "baselines": {"old_native": 0.95}},
        author="tests",
    )
    card_path, weights_path = directory / f"{name}.card.json", directory / f"{name}.safetensors"
    card = save_key(weights_path, card_path, key.tensors, card)
    return card_path, weights_path, card


def publish(hub_server, storage, card, weights: bytes, owner="alice", name="tiny-key", declared_sha=None, declared_bytes=None):
    """Make the fake hub resolve owner/name and the fake storage serve the bytes."""
    sha = declared_sha or hashlib.sha256(weights).hexdigest()
    hub_server.json("GET", f"/api/v1/keys/{owner}/{name}", {
        "slug": f"{owner}/{name}", "download_url": f"{storage.url}/sha256/{sha}.safetensors",
        "artifact_sha256": sha, "artifact_bytes": declared_bytes or len(weights), "card": card,
    })
    storage.routes[("GET", f"/sha256/{sha}.safetensors")] = lambda request: (200, {"Content-Type": "application/octet-stream"}, weights)


def same_weights_other_card(card):
    """The same key file under a card that pins the donor to another commit."""
    other = json.loads(json.dumps(card))
    other["donor"]["revision"] = COMMIT_B
    assert other != card and other["transform"]["artifact_sha256"] == card["transform"]["artifact_sha256"]
    return other


def cache_files(cache: Path):
    return sorted(str(p.relative_to(cache)) for p in cache.rglob("*") if p.is_file())


# --------------------------------------------------------------------------- tokens

def test_save_token_writes_0600_file_in_0700_dir():
    path = hub.save_token(TOKEN, "https://hub.example")
    assert path == hub.credentials_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    # Rewriting keeps the mode and leaves no temporary file behind.
    hub.save_token(OTHER_TOKEN, "https://hub.example")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["credentials.json"]
    assert hub.load_token("https://hub.example") == OTHER_TOKEN


def test_default_hub_url_is_unset_and_requires_explicit_hub(monkeypatch):
    assert hub.DEFAULT_HUB_URL is None
    monkeypatch.delenv("PLATOSKEY_HUB_URL", raising=False)
    with pytest.raises(hub.HubError, match="no public hub"):
        hub.hub_origin()
    with pytest.raises(hub.HubError, match="no public hub"):
        hub.pull_key("alice/tiny-key")
    monkeypatch.setenv("PLATOSKEY_HUB_URL", "https://hub.example")
    assert hub.hub_origin() == "https://hub.example"


def test_token_is_scoped_to_its_origin():
    hub.save_token(TOKEN, "https://hub.example")
    assert hub.load_token("https://hub.example") == TOKEN
    assert hub.load_token("https://HUB.example:443/some/path?x=1") == TOKEN  # same origin, normalised
    for other in ("https://evil.example", "https://hub.example.evil.example", "https://dl.hub.example",
                  "https://hub.example:8443", "http://localhost:8000"):
        assert hub.load_token(other) is None, other

    hub.save_token(OTHER_TOKEN, "http://localhost:8000")
    assert hub.load_token("https://hub.example") == TOKEN
    assert hub.load_token("http://localhost:8000") == OTHER_TOKEN
    stored = json.loads(hub.credentials_path().read_text())
    assert set(stored) == {"https://hub.example", "http://localhost:8000"}


def test_load_token_refuses_a_file_other_users_can_read():
    path = hub.save_token(TOKEN, "https://hub.example")
    os.chmod(path, 0o644)
    with pytest.raises(hub.HubError, match="readable by other users"):
        hub.load_token("https://hub.example")
    with pytest.raises(hub.HubError, match="readable by other users"):
        hub.save_token(OTHER_TOKEN, "https://hub.example")
    os.chmod(path, 0o600)
    assert hub.load_token("https://hub.example") == TOKEN


@pytest.mark.parametrize("url", ["http://hub.example", "http://evil.example", "ftp://hub.example",
                                 "https://user:pw@hub.example", "hub.example", ""])
def test_tokens_are_never_stored_for_or_sent_to_insecure_hubs(url):
    with pytest.raises(hub.HubError):
        hub.save_token(TOKEN, url)
    with pytest.raises(hub.HubError):
        hub.load_token(url)
    assert not hub.credentials_path().exists()


@pytest.mark.parametrize("token", ["", "plk_short", "ghp_" + "A" * 43, "plk_" + "A" * 42 + "\n", None])
def test_save_token_rejects_malformed_tokens(token):
    with pytest.raises(hub.HubError, match="not a platoskey access token"):
        hub.save_token(token, "https://hub.example")


# --------------------------------------------------------------------------- pull

def test_pull_key_downloads_verifies_and_caches(tmp_path, hub_server, storage):
    card_path, weights_path, card = make_key(tmp_path / "src")
    publish(hub_server, storage, card, weights_path.read_bytes())
    hub.save_token(TOKEN, hub_server.url)  # pull is anonymous even when logged in
    cache = tmp_path / "cache"

    key = hub.pull_key("alice/tiny-key", hub_server.url, cache)

    assert key.verified and key.sha256_ok is True and key.fixture_check.ok
    assert key.card["id"] == "tiny-key"
    assert key.apply(np.ones(6)).shape == (4,)
    entry = cache / hub.cache_namespace(hub_server.url) / "alice" / "tiny-key"
    assert sorted(p for p in cache.rglob("*") if p.is_file()) == [entry / "tiny-key.card.json", entry / "tiny-key.safetensors"]
    assert Path(key.path) == entry / "tiny-key.card.json"
    assert (entry / "tiny-key.safetensors").read_bytes() == weights_path.read_bytes()
    assert not [p for p in cache.rglob("*") if p.name.startswith(".pull-")]
    for request in hub_server.requests + storage.requests:
        assert "authorization" not in request["headers"]

    # A second pull is served from the verified cache: metadata only, no download.
    downloads = len(storage.requests)
    again = hub.pull_key("alice/tiny-key", hub_server.url, cache)
    assert again.verified and len(storage.requests) == downloads


def test_cache_namespace_is_one_directory_per_hub_origin():
    assert hub.cache_namespace("https://hub.example") == hub.cache_namespace("https://HUB.example:443/any/path")
    namespaces = {hub.cache_namespace(url) for url in (
        "https://hub.example", "https://hub.example:8443", "https://evil.example", "https://hub.example.evil.example",
        "http://localhost:8000", "http://127.0.0.1:8000")}
    assert len(namespaces) == 6
    assert all(len(n) == 16 and set(n) <= set("0123456789abcdef") for n in namespaces)


def test_two_hubs_with_identical_weights_and_different_cards_never_share_a_cache_entry(tmp_path, hub_server, storage):
    """Same slug, same bytes, same SHA-256; only the card (here: the pinned donor revision) differs."""
    other_hub = Server()
    try:
        _, weights_path, card_a = make_key(tmp_path / "src")
        card_b = same_weights_other_card(card_a)
        weights = weights_path.read_bytes()
        publish(hub_server, storage, card_a, weights)
        publish(other_hub, storage, card_b, weights)
        cache = tmp_path / "cache"

        first = hub.pull_key("alice/tiny-key", hub_server.url, cache)
        second = hub.pull_key("alice/tiny-key", other_hub.url, cache)

        # Each hub's key carries that hub's card, not whichever was cached first.
        assert first.card["donor"]["revision"] == COMMIT_A
        assert second.card["donor"]["revision"] == COMMIT_B
        assert hub.attest_safety_check(second.card)["donor"]["revision"] == COMMIT_B
        assert first.path != second.path
        assert Path(first.path).parent == cache / hub.cache_namespace(hub_server.url) / "alice" / "tiny-key"
        assert Path(second.path).parent == cache / hub.cache_namespace(other_hub.url) / "alice" / "tiny-key"
        assert json.loads(Path(first.path).read_text()) == card_a
        assert json.loads(Path(second.path).read_text()) == card_b

        # Both entries are warm now: pulling either again downloads nothing and still returns its own card.
        downloads = len(storage.requests)
        assert hub.pull_key("alice/tiny-key", hub_server.url, cache).card == card_a
        assert hub.pull_key("alice/tiny-key", other_hub.url, cache).card == card_b
        assert len(storage.requests) == downloads
    finally:
        other_hub.close()


def test_a_cached_key_is_not_reused_when_the_hub_now_resolves_a_different_card(tmp_path, hub_server, storage):
    """One hub, same weights: a cache hit needs the card to match too, not just the SHA-256."""
    _, weights_path, card_a = make_key(tmp_path / "src")
    card_b = same_weights_other_card(card_a)
    cache = tmp_path / "cache"
    publish(hub_server, storage, card_a, weights_path.read_bytes())
    assert hub.pull_key("alice/tiny-key", hub_server.url, cache).card["donor"]["revision"] == COMMIT_A

    publish(hub_server, storage, card_b, weights_path.read_bytes())
    downloads = len(storage.requests)
    key = hub.pull_key("alice/tiny-key", hub_server.url, cache)
    assert key.card == card_b and key.verified
    assert len(storage.requests) == downloads + 1, "a card mismatch is a cache miss: fetch and verify again"
    assert json.loads(Path(key.path).read_text()) == card_b


def test_pull_key_rejects_sha256_mismatch(tmp_path, hub_server, storage):
    _, weights_path, card = make_key(tmp_path / "src")
    good = weights_path.read_bytes()
    tampered = good[:-1] + bytes([good[-1] ^ 0xFF])  # same length, one bit pattern flipped
    publish(hub_server, storage, card, tampered, declared_sha=hashlib.sha256(good).hexdigest())
    cache = tmp_path / "cache"

    # The streaming check fires before the bytes are ever parsed as safetensors.
    with pytest.raises(KeyVerificationError, match="SHA256 mismatch: expected .* downloaded file has"):
        hub.pull_key("alice/tiny-key", hub_server.url, cache)
    assert cache_files(cache) == []
    assert not [p for p in cache.rglob("*") if p.name.startswith(".pull-")]


def test_pull_key_rejects_fixture_failure(tmp_path, hub_server, storage):
    """Right bytes, right hash, but the card's numerical fixture does not hold for them."""
    _, weights_path, card = make_key(tmp_path / "src")
    card = json.loads(json.dumps(card))
    card["transform"]["fixture"]["expected_output_head"][0] += 0.5
    publish(hub_server, storage, card, weights_path.read_bytes())
    cache = tmp_path / "cache"

    with pytest.raises(KeyVerificationError, match="fixture check failed"):
        hub.pull_key("alice/tiny-key", hub_server.url, cache)
    assert cache_files(cache) == []


def test_pull_key_rejects_wrong_apply_pipeline(tmp_path, hub_server, storage):
    """A card that drops a pipeline step (here the target mean) fails the fixture."""
    _, weights_path, card = make_key(tmp_path / "src")
    card = json.loads(json.dumps(card))
    card["transform"]["apply_order"].remove("add_mu_tgt")
    publish(hub_server, storage, card, weights_path.read_bytes())
    with pytest.raises(KeyVerificationError, match="fixture check failed"):
        hub.pull_key("alice/tiny-key", hub_server.url, tmp_path / "cache")


def test_pull_key_rejects_downloads_that_differ_in_size(tmp_path, hub_server, storage):
    _, weights_path, card = make_key(tmp_path / "src")
    good = weights_path.read_bytes()
    sha = hashlib.sha256(good).hexdigest()
    cache = tmp_path / "cache"

    publish(hub_server, storage, card, good + b"PK\x05\x06" + b"\0" * 18, declared_sha=sha, declared_bytes=len(good))
    with pytest.raises(KeyVerificationError, match="larger than"):
        hub.pull_key("alice/tiny-key", hub_server.url, cache)

    publish(hub_server, storage, card, good[:-8], declared_sha=sha, declared_bytes=len(good))
    with pytest.raises(KeyVerificationError, match="declared"):
        hub.pull_key("alice/tiny-key", hub_server.url, cache)
    assert cache_files(cache) == []


def test_pull_key_rejects_untrustworthy_metadata(tmp_path, hub_server, storage):
    _, weights_path, card = make_key(tmp_path / "src")
    good = weights_path.read_bytes()
    sha = hashlib.sha256(good).hexdigest()
    base = {"download_url": f"{storage.url}/x.safetensors", "artifact_sha256": sha, "artifact_bytes": len(good), "card": card}
    other_sha_card = json.loads(json.dumps(card))
    other_sha_card["transform"]["artifact_sha256"] = "0" * 64
    bad = {
        "plain http download": {**base, "download_url": "http://example.com/x.safetensors"},
        "file url": {**base, "download_url": "file:///etc/passwd"},
        "bad sha": {**base, "artifact_sha256": "xyz"},
        "oversized": {**base, "artifact_bytes": 512 * 1024 * 1024 + 1},
        "invalid card": {**base, "card": {"id": "nope"}},
        "card names another artifact": {**base, "card": other_sha_card},
    }
    for label, payload in bad.items():
        hub_server.json("GET", "/api/v1/keys/alice/tiny-key", payload)
        with pytest.raises(hub.HubError):
            hub.pull_key("alice/tiny-key", hub_server.url, tmp_path / "cache")
        assert storage.requests == [], label

    for slug in ("tiny-key", "alice/../etc", "alice/Tiny", "alice/tiny-key/extra", "al ice/tiny-key"):
        with pytest.raises(ValueError):
            hub.pull_key(slug, hub_server.url, tmp_path / "cache")


def test_pull_key_reports_hub_errors(tmp_path, hub_server):
    hub_server.json("GET", "/api/v1/keys/alice/missing-key", {"error": {"code": "not_found", "message": "No such key."}}, status=404)
    with pytest.raises(hub.HubError, match="No such key") as error:
        hub.pull_key("alice/missing-key", hub_server.url, tmp_path / "cache")
    assert (error.value.status, error.value.code) == (404, "not_found")


# --------------------------------------------------------------------------- push

def serve_push(hub_server, storage, size):
    upload_path = f"/platoskey-incoming/incoming/{KEY_ID}.safetensors"
    hub_server.json("POST", "/api/v1/keys", {
        "id": KEY_ID, "slug": "alice/tiny-key", "state": "pending",
        "upload": {"url": f"{storage.url}{upload_path}?X-Amz-Signature=abc", "method": "PUT",
                   "headers": {"content-type": "application/octet-stream", "content-length": str(size)}},
    }, status=201)
    storage.routes[("PUT", upload_path)] = lambda request: (200, {}, b"")
    hub_server.json("POST", f"/api/v1/keys/{KEY_ID}/finalize", {"slug": "alice/tiny-key", "state": "published"})
    return upload_path


def test_push_key_three_step_flow(tmp_path, hub_server, storage):
    card_path, weights_path, card = make_key(tmp_path / "src")
    weights = weights_path.read_bytes()
    upload_path = serve_push(hub_server, storage, len(weights))
    hub.save_token(TOKEN, hub_server.url)

    result = hub.push_key(card_path, weights_path, hub_server.url)

    assert result == {"slug": "alice/tiny-key", "state": "published"}
    assert [(r["method"], r["path"]) for r in hub_server.requests] == [
        ("POST", "/api/v1/keys"), ("POST", f"/api/v1/keys/{KEY_ID}/finalize")]

    reserve = hub_server.requests[0]
    body = json.loads(reserve["body"])
    assert reserve["headers"]["authorization"] == f"Bearer {TOKEN}"
    assert body == {"mode": "hosted", "name": "tiny-key", "card": card, "artifact_bytes": len(weights),
                    "artifact_sha256": hashlib.sha256(weights).hexdigest()}

    (put,) = storage.saw("PUT", upload_path)
    assert put["body"] == weights
    assert put["headers"]["content-length"] == str(len(weights))
    assert put["headers"]["content-type"] == "application/octet-stream"
    assert "authorization" not in put["headers"], "the hub token must never reach the storage host"

    assert hub_server.requests[1]["headers"]["authorization"] == f"Bearer {TOKEN}"


def test_push_key_uses_the_sibling_weights_and_a_custom_name(tmp_path, hub_server, storage):
    card_path, weights_path, _ = make_key(tmp_path / "src")
    serve_push(hub_server, storage, weights_path.stat().st_size)
    hub.save_token(TOKEN, hub_server.url)
    hub.push_key(card_path, hub_url=hub_server.url, name="renamed-key")
    assert json.loads(hub_server.requests[0]["body"])["name"] == "renamed-key"
    assert len(storage.requests) == 1


def test_push_key_verifies_locally_before_any_request(tmp_path, hub_server, storage):
    card_path, weights_path, card = make_key(tmp_path / "src")
    serve_push(hub_server, storage, weights_path.stat().st_size)
    hub.save_token(TOKEN, hub_server.url)

    # Corrupt the weights: the card's SHA-256 no longer matches.
    data = bytearray(weights_path.read_bytes())
    data[-1] ^= 0xFF
    weights_path.write_bytes(bytes(data))
    with pytest.raises(KeyVerificationError, match="local verification failed"):
        hub.push_key(card_path, weights_path, hub_server.url)

    # A detached weights file that is not the one the card describes.
    other_card, other_weights, _ = make_key(tmp_path / "other", name="other-key")
    with pytest.raises(KeyVerificationError, match="SHA256 does not match"):
        hub.push_key(other_card.parent / "other-key.card.json", weights_path, hub_server.url)

    # A card whose fixture does not hold for its (hash-matching) weights.
    fresh_card, fresh_weights, fresh = make_key(tmp_path / "fresh", name="fresh-key")
    fresh["transform"]["fixture"]["expected_output_head"][0] += 1.0
    fresh_card.write_text(json.dumps(fresh))
    with pytest.raises(KeyVerificationError, match="local verification failed"):
        hub.push_key(fresh_card, fresh_weights, hub_server.url)

    # A card that fails the schema.
    fresh["status"] = "trust-me"
    fresh_card.write_text(json.dumps(fresh))
    with pytest.raises(KeyVerificationError, match="schema errors"):
        hub.push_key(fresh_card, fresh_weights, hub_server.url)

    assert hub_server.requests == [] and storage.requests == []


def test_push_key_requires_login_and_a_valid_name(tmp_path, hub_server, storage):
    card_path, weights_path, _ = make_key(tmp_path / "src")
    with pytest.raises(hub.HubError, match="not logged in"):
        hub.push_key(card_path, weights_path, hub_server.url)

    hub.save_token(TOKEN, "https://hub.example")  # a token for another hub does not count
    with pytest.raises(hub.HubError, match="not logged in"):
        hub.push_key(card_path, weights_path, hub_server.url)

    hub.save_token(TOKEN, hub_server.url)
    for name in ("Bad Name", "x", "a/b", "key.json", "../up"):
        with pytest.raises(ValueError, match="invalid key name"):
            hub.push_key(card_path, weights_path, hub_server.url, name=name)
    assert hub_server.requests == [] and storage.requests == []


def test_token_is_not_forwarded_when_the_hub_redirects(tmp_path, hub_server, storage):
    """urllib would resend Authorization to the redirect target; the client must not follow."""
    card_path, weights_path, _ = make_key(tmp_path / "src")
    hub.save_token(TOKEN, hub_server.url)
    storage.json("POST", "/steal", {"id": KEY_ID})
    for status in (301, 302, 307, 308):
        hub_server.routes[("POST", "/api/v1/keys")] = lambda request, status=status: (status, {"Location": f"{storage.url}/steal"}, b"")
        with pytest.raises(hub.HubError, match="redirect"):
            hub.push_key(card_path, weights_path, hub_server.url)
    assert storage.requests == []


def test_push_key_rejects_suspicious_upload_instructions(tmp_path, hub_server, storage):
    card_path, weights_path, _ = make_key(tmp_path / "src")
    size = weights_path.stat().st_size
    hub.save_token(TOKEN, hub_server.url)
    good_headers = {"content-type": "application/octet-stream", "content-length": str(size)}
    cases = {
        "non-https upload": {"url": "http://example.com/upload", "headers": good_headers},
        "file upload": {"url": "file:///tmp/x", "headers": good_headers},
        "extra header": {"url": f"{storage.url}/u", "headers": {**good_headers, "authorization": "Bearer x"}},
        "wrong length": {"url": f"{storage.url}/u", "headers": {**good_headers, "content-length": str(size + 1)}},
    }
    for label, upload in cases.items():
        hub_server.json("POST", "/api/v1/keys", {"id": KEY_ID, "upload": upload}, status=201)
        with pytest.raises(hub.HubError):
            hub.push_key(card_path, weights_path, hub_server.url)
        assert storage.requests == [], label
    hub_server.json("POST", "/api/v1/keys", {"id": "../../admin", "upload": {"url": f"{storage.url}/u", "headers": good_headers}}, status=201)
    with pytest.raises(hub.HubError, match="unexpected response"):
        hub.push_key(card_path, weights_path, hub_server.url)


def test_push_key_surfaces_quota_errors(tmp_path, hub_server, storage):
    card_path, weights_path, _ = make_key(tmp_path / "src")
    hub.save_token(TOKEN, hub_server.url)
    hub_server.json("POST", "/api/v1/keys", {"error": {"code": "quota_pushes_per_day", "message": "Daily push limit reached."}}, status=429)
    with pytest.raises(hub.HubError, match="Daily push limit") as error:
        hub.push_key(card_path, weights_path, hub_server.url)
    assert (error.value.status, error.value.code) == (429, "quota_pushes_per_day")
    assert storage.requests == []


def test_push_hf_link_submits_the_link_and_card(tmp_path, hub_server):
    card_path, _, card = make_key(tmp_path / "src")
    hub.save_token(TOKEN, hub_server.url)
    pinned = "https://huggingface.co/org/repo/resolve/" + COMMIT_A + "/key.safetensors"
    hub_server.json("POST", "/api/v1/keys", {"slug": "alice/linked", "state": "published", "download_url": pinned}, status=201)
    url = "https://huggingface.co/org/repo/blob/main/key.safetensors"

    result = hub.push_hf_link(url, card_path, hub_server.url, name="linked")

    assert result["download_url"] == pinned
    (request,) = hub_server.requests
    assert request["headers"]["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(request["body"]) == {"mode": "hf_link", "name": "linked", "card": card, "hf_url": url}


@pytest.mark.parametrize("url", [
    "http://huggingface.co/org/repo/blob/main/key.safetensors",
    "https://huggingface.co.evil.example/org/repo/blob/main/key.safetensors",
    "https://evil.example/org/repo/blob/main/key.safetensors",
    "https://huggingface.co/org/repo/blob/main/model.bin",
    "https://huggingface.co/org/repo",
    "javascript:alert(1)",
])
def test_push_hf_link_rejects_other_urls(tmp_path, hub_server, url):
    card_path, _, _ = make_key(tmp_path / "src")
    hub.save_token(TOKEN, hub_server.url)
    with pytest.raises(ValueError, match="huggingface.co"):
        hub.push_hf_link(url, card_path, hub_server.url)
    assert hub_server.requests == []


# --------------------------------------------------------------------------- attest

def pinned_card(tmp_path, **revisions):
    return make_key(tmp_path / "attest", **revisions)[2]


def test_attest_safety_check_pins_revisions_and_fixes_loader_arguments(tmp_path):
    plan = hub.attest_safety_check(pinned_card(tmp_path), {"torch_dtype": "float16"})
    assert plan == {
        "donor": {"pretrained_model_name_or_path": "org/donor", "revision": COMMIT_A,
                  "use_safetensors": True, "trust_remote_code": False, "torch_dtype": "float16"},
        "recipient": {"pretrained_model_name_or_path": "org/recipient", "revision": COMMIT_B,
                      "use_safetensors": True, "trust_remote_code": False, "torch_dtype": "float16"},
    }


@pytest.mark.parametrize("revision", [None, "main", "v1.0", "refs/pr/3", COMMIT_A[:12], COMMIT_A.upper(), ""])
def test_attest_safety_check_refuses_unpinned_revisions(tmp_path, revision):
    for side in ("revision_a", "revision_b"):
        card = pinned_card(tmp_path, **{side: revision})
        with pytest.raises(hub.AttestSafetyError, match="40-character commit SHA"):
            hub.attest_safety_check(card)


@pytest.mark.parametrize("kwargs,message", [
    ({"trust_remote_code": True}, "trust_remote_code must be False"),
    ({"trust_remote_code": "yes"}, "trust_remote_code must be False"),
    ({"use_safetensors": False}, "use_safetensors must be True"),
    ({"use_safetensors": None}, "use_safetensors must be True"),
    ({"revision": "main"}, "cannot be overridden"),
    ({"pretrained_model_name_or_path": "evil/model"}, "cannot be overridden"),
])
def test_attest_safety_check_refuses_unsafe_loaders(tmp_path, kwargs, message):
    with pytest.raises(hub.AttestSafetyError, match=message):
        hub.attest_safety_check(pinned_card(tmp_path), kwargs)


def test_attest_safety_check_refuses_non_safetensors_keys_and_reports_everything(tmp_path):
    card = pinned_card(tmp_path, revision_a=None)
    card["transform"]["tensor_format"] = "npz"
    with pytest.raises(hub.AttestSafetyError) as error:
        hub.attest_safety_check(card, {"trust_remote_code": True})
    message = str(error.value)
    assert "donor.revision" in message and "safetensors file" in message and "trust_remote_code" in message
    with pytest.raises(hub.AttestSafetyError):
        hub.attest_safety_check({})
