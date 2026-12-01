#!/usr/bin/env python3
"""Seed the hub database from registry/index.json. Idempotent; standard library only.

    SUPABASE_URL=https://<project>.supabase.co \\
    SUPABASE_SERVICE_ROLE_KEY=... \\
    python3 supabase/seed_from_registry.py --owner platoskey

What it does (same rules as web/scripts/sync-registry.mjs):

* Cards with safetensors weights, a SHA-256 and a numerical fixture become **keys** owned
  by ``--owner``, named after the card id. The local weights file is located and hashed;
  a key whose bytes do not match its card is skipped. A key is inserted as ``published``
  only if its object is already downloadable from ``--download-origin`` with the right
  size; otherwise it is inserted as ``pending`` and the upload command is printed. Run
  the script again after uploading to publish it.
* Every other card (a result reported without pullable weights) becomes an open
  **request**, so the board starts with real demand. Publishing a key for the same
  (track, donor, recipient) fulfils the request automatically.

Without SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY, or with --dry-run, it prints the plan
and changes nothing. ``--owner`` must already have signed in to the hub once with GitHub
(profiles are created by the signup trigger, never by this script).

Published keys are immutable: if a card changed after its key was published, the script
reports it and leaves the row alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_BYTES = 512 * 1024 * 1024


def hub_name(card_id: str) -> str:
    """Card ids longer than a hub name are shortened deterministically (mirrors sync-registry.mjs)."""
    if NAME_RE.fullmatch(card_id) and not card_id.endswith(".json"):
        return card_id
    digest = hashlib.sha256(card_id.encode()).hexdigest()[:8]
    base = re.sub(r"^[^a-z0-9]+", "", re.sub(r"[^a-z0-9._-]+", "-", card_id.lower()))[:55]
    return f"{re.sub(r'[._-]+$', '', base)}-{digest}"


def https_url(value) -> str | None:
    if not isinstance(value, str) or len(value) > 500:
        return None
    parts = urllib.parse.urlsplit(value)
    return value if parts.scheme == "https" and parts.hostname and not parts.username and not parts.password else None


def is_pullable(entry: dict) -> bool:
    tr, ver = entry["transform"], entry.get("verification") or {}
    return (
        tr.get("tensor_format") == "safetensors"
        and isinstance(tr.get("artifact_sha256"), str) and bool(SHA256_RE.fullmatch(tr["artifact_sha256"]))
        and tr.get("fixture") is not None
        and isinstance(entry["donor"].get("dim"), int) and isinstance(entry["recipient"].get("dim"), int)
        and ver.get("schema_ok") is not False and ver.get("sha256_ok") is not False and ver.get("fixture_ok") is not False
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_weights(card: dict, search: list[Path]) -> Path | None:
    name = card["transform"].get("artifact_url")
    if not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".safetensors"):
        return None
    for directory in search:
        for candidate in (directory / name, *sorted(directory.glob(f"*/{name}"))):
            if candidate.is_file():
                return candidate
    return None


class Rest:
    def __init__(self, url: str, service_key: str):
        self.base = url.rstrip("/") + "/rest/v1/"
        self.headers = {"apikey": service_key, "Authorization": f"Bearer {service_key}", "Accept": "application/json"}

    def call(self, method: str, path: str, body=None, prefer: str | None = None):
        headers = dict(self.headers)
        data = None
        if body is not None:
            data = json.dumps(body, allow_nan=False).encode()
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                text = response.read().decode()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("message") or detail
            except (ValueError, AttributeError):
                pass
            raise RuntimeError(f"{method} {path.split('?')[0]} failed with HTTP {e.code}: {detail}") from None
        return json.loads(text) if text else None


def object_is_served(url: str, size: int) -> bool:
    """True when the download URL already serves exactly `size` bytes."""
    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "platoskey-seed"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status == 200 and int(response.headers.get("Content-Length") or -1) == size
    except (urllib.error.URLError, ValueError, OSError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", type=Path, default=REPO / "registry" / "index.json")
    parser.add_argument("--owner", default="platoskey", help="GitHub handle that will own the seeded keys and requests")
    parser.add_argument("--weights-dir", type=Path, action="append", default=None,
                        help="where to look for weights (default: registry/cards and artifacts/runs/*)")
    parser.add_argument("--download-origin", default="https://dl.platoskey.dev")
    parser.add_argument("--public-bucket", default="platoskey-public", help="R2 bucket name, used in the printed upload commands")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; change nothing")
    args = parser.parse_args()

    index = json.loads(args.index.read_text())
    cards = index["cards"]
    search = args.weights_dir or [REPO / "registry" / "cards", REPO / "artifacts" / "runs"]
    origin = args.download_origin.rstrip("/")
    if not https_url(origin):
        parser.error("--download-origin must be an https:// URL")

    keys, requests, problems = [], [], []
    for entry in cards:
        card = {k: v for k, v in entry.items() if k not in ("card_path", "verification")}
        if not is_pullable(entry):
            requests.append({
                "p_track": card["track"], "p_donor_model": card["donor"]["model_id"][:200],
                "p_recipient_model": card["recipient"]["model_id"][:200], "p_note": card["title"][:280],
                "p_source_url": https_url(card["attribution"].get("source_url")) or https_url(card["transform"].get("artifact_url")),
            })
            continue
        sha = card["transform"]["artifact_sha256"]
        weights = find_weights(card, search)
        if weights is None:
            problems.append(f"{card['id']}: weights file {card['transform'].get('artifact_url')!r} not found; skipped")
            continue
        size = weights.stat().st_size
        if size > MAX_BYTES or sha256_file(weights) != sha:
            problems.append(f"{card['id']}: {weights} does not match the card (size or SHA-256); skipped")
            continue
        url = f"{origin}/sha256/{sha}.safetensors"
        # The hub never stores author-supplied shell text, and the card points at the hosted object.
        card["evaluation"] = {**card["evaluation"], "repro_command": None}
        card["transform"] = {**card["transform"], "artifact_url": url}
        keys.append({"name": hub_name(card["id"]), "card": card, "artifact_sha256": sha, "artifact_bytes": size,
                     "artifact_url": url, "hosted": True, "weights": weights})

    names = [key["name"] for key in keys]
    if len(set(names)) != len(names):
        print("error: two cards map to the same hub name", file=sys.stderr)
        return 1

    url, service_key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    live = bool(url and service_key) and not args.dry_run
    print(f"{args.index}: {len(cards)} cards -> {len(keys)} keys, {len(requests)} requests"
          + ("" if live else "  [dry run: set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to apply]"))
    total = sum(key["artifact_bytes"] for key in keys)
    print(f"hosted bytes to seed: {total} ({total / 2**20:.1f} MiB of the 8192 MiB global ceiling)")
    for problem in problems:
        print(f"  ! {problem}")

    if not live:
        for key in keys:
            print(f"  key      {args.owner}/{key['name']}  {key['artifact_bytes']} bytes  sha256 {key['artifact_sha256'][:12]}…")
        for request in requests:
            print(f"  request  [{request['p_track']}] {request['p_donor_model']} -> {request['p_recipient_model']}")
        return 1 if problems else 0

    rest = Rest(url, service_key)
    handle = urllib.parse.quote(args.owner, safe="")
    owners = rest.call("GET", f"profiles?handle=eq.{handle}&select=id,handle,banned_at")
    if not owners:
        print(f"error: no profile for @{args.owner}. Sign in to the hub once with that GitHub account, then re-run.", file=sys.stderr)
        return 1
    owner_id = owners[0]["id"]
    existing = {row["name"]: row for row in rest.call(
        "GET", f"keys?owner_id=eq.{owner_id}&select=id,name,state,artifact_sha256")}

    uploads = []
    for key in keys:
        slug = f"{args.owner}/{key['name']}"
        row = existing.get(key["name"])
        served = object_is_served(key["artifact_url"], key["artifact_bytes"])
        state = "published" if served else "pending"
        fields = {k: key[k] for k in ("card", "artifact_sha256", "artifact_bytes", "artifact_url", "hosted")}
        if not served:
            uploads.append(key)
        try:
            if row is None:
                rest.call("POST", "keys", {"owner_id": owner_id, "name": key["name"], "state": state, **fields}, prefer="return=minimal")
                print(f"  {state:9s} {slug} (new)")
            elif row["state"] == "pending":
                rest.call("PATCH", f"keys?id=eq.{row['id']}&state=eq.pending", {"state": state, **fields}, prefer="return=minimal")
                print(f"  {state:9s} {slug}")
            elif row["state"] == "published" and row["artifact_sha256"] == key["artifact_sha256"]:
                # A no-op when nothing changed; the database refuses the write if the card did.
                rest.call("PATCH", f"keys?id=eq.{row['id']}", fields, prefer="return=minimal")
                print(f"  unchanged {slug}")
            else:
                problems.append(f"{slug}: already {row['state']} with different weights; publish the new key under a new name")
        except RuntimeError as e:
            if "published_key_immutable" in str(e):
                problems.append(f"{slug}: the card changed after this key was published; publish it under a new name")
            else:
                problems.append(f"{slug}: {e}")

    for request in requests:
        try:
            result = rest.call("POST", "rpc/create_or_upvote_request", {"p_user_id": owner_id, **request})
            created = bool(result and result[0].get("created"))
            print(f"  request   [{request['p_track']}] {request['p_donor_model']} -> {request['p_recipient_model']}"
                  + (" (new)" if created else ""))
        except RuntimeError as e:
            problems.append(f"request {request['p_donor_model']} -> {request['p_recipient_model']}: {e}")

    if uploads:
        print("\nNot downloadable yet. Upload these objects, then run this script again to publish them:")
        for key in uploads:
            print(f"  npx wrangler r2 object put {args.public_bucket}/sha256/{key['artifact_sha256']}.safetensors"
                  f" --file {key['weights']} --content-type application/octet-stream --content-disposition attachment"
                  ' --cache-control "public, max-age=31536000, immutable" --remote')
    for problem in problems:
        print(f"  ! {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
