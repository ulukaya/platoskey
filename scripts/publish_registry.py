#!/usr/bin/env python3
"""Copy finished benchmark runs into the registry: card, weights and the evidence behind the card.

For every ``<runs>/<slug>/<slug>.card.json`` (directories starting with ``_`` are scratch):

* the card is verified (schema, SHA-256, numerical fixture) and refused if it mentions a local path;
* card and weights go to ``registry/cards/``. Weights are git-ignored except the quickstart example;
* the per-example log (gzipped), layer grid, calibration curve and run summary go to
  ``registry/evidence/<slug>/``. ``scripts/analyze_runs.py`` reads only that directory;
* a run named ``<slug>--s<seed>`` is another seed of ``<slug>``: only its summary and log are
  kept, under ``registry/evidence/<slug>/replicates/seed<seed>/``.

Then the index is rebuilt with every local weights file required and checked.

    python scripts/publish_registry.py [--runs artifacts/runs] [--registry registry]
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from platoskey.io import load_card, verify_card_file

REPO = Path(__file__).resolve().parents[1]
# (file in the run directory, name in the evidence directory); "{slug}" is the card id.
EVIDENCE = (
    ("results.jsonl", "results.jsonl.gz"),
    ("{slug}.per_query.jsonl", "per_query.jsonl.gz"),
    ("layer_grid.json", "layer_grid.json"),
    ("learning_curve.json", "learning_curve.json"),
    ("summary.json", "summary.json"),
    ("{slug}.summary.json", "summary.json"),
)
REPLICATE_SKIP = {"layer_grid.json", "learning_curve.json"}


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def gzip_bytes(data: bytes) -> bytes:
    """Gzip without a timestamp or file name, so the same log always gives the same bytes."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as f:
        f.write(data)
    return buf.getvalue()


def publish(runs: Path, registry: Path) -> list[str]:
    """Publish every finished run under ``runs`` into ``registry``; returns the published card ids."""
    published = []
    for run in sorted(p for p in runs.iterdir() if p.is_dir() and not p.name.startswith("_")):
        slug = run.name
        card_path = run / f"{slug}.card.json"
        if not card_path.is_file():
            continue
        report = verify_card_file(card_path)
        if not (report["ok"] and report["sha256_ok"] is True and report["fixture_ok"] is True):
            raise SystemExit(f"{card_path}: does not verify: {report}")
        text = card_path.read_text(encoding="utf-8")
        for private in (str(Path.home()), "/Users/", "/home/"):
            if private in text:
                raise SystemExit(f"{card_path}: mentions a local path ({private}); re-run with relative paths")
        if load_card(card_path)["id"] != slug:
            raise SystemExit(f"{card_path}: card id does not match its directory name")

        # "<card id>--s<seed>" is another seed of a published run: its summary and log become
        # evidence of that card (replicates/seed<seed>/); its key and card are not published.
        base, _, seed = slug.partition("--s")
        evidence = registry / "evidence" / base / "replicates" / f"seed{seed}" if seed else registry / "evidence" / slug
        if seed and not seed.isdigit():
            raise SystemExit(f"{run}: replicate directories are named <card id>--s<seed>")
        for source, name in EVIDENCE:
            src = run / source.format(slug=slug)
            if src.is_file() and not (seed and name in REPLICATE_SKIP):
                data = src.read_bytes()
                write_atomic(evidence / name, gzip_bytes(data) if name.endswith(".gz") else data)
        if seed:
            continue
        dest_card = registry / "cards" / f"{slug}.card.json"
        if dest_card.is_file():
            # Preserve curated endpoint licenses and withholding notes when re-publishing a run.
            incoming = json.loads(text)
            existing = json.loads(dest_card.read_text(encoding="utf-8"))
            for side in ("donor", "recipient"):
                if not incoming.get(side, {}).get("license") and existing.get(side, {}).get("license"):
                    incoming[side]["license"] = existing[side]["license"]
            if existing.get("notes") and not incoming.get("notes"):
                incoming["notes"] = existing["notes"]
            elif existing.get("notes") and "Gemma Terms of Use" in existing["notes"] and "Gemma Terms of Use" not in (incoming.get("notes") or ""):
                incoming["notes"] = existing["notes"]
            text = json.dumps(incoming, indent=2) + "\n"
        write_atomic(dest_card, text.encode())
        shutil.copyfile(run / f"{slug}.safetensors", registry / "cards" / f"{slug}.safetensors")
        published.append(slug)
    return published


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=REPO / "artifacts" / "runs")
    parser.add_argument("--registry", type=Path, default=REPO / "registry")
    parser.add_argument("--no-index", action="store_true", help="skip rebuilding <registry>/index.json")
    args = parser.parse_args(argv)
    published = publish(args.runs, args.registry)
    print(f"published {len(published)} runs: {', '.join(published)}")
    if not args.no_index:
        subprocess.run([sys.executable, "-m", "platoskey.cli", "build-index", "--cards-dir", str(args.registry / "cards"),
                        "--out", str(args.registry / "index.json"), "--require-weights"], check=True)
        index = json.loads((args.registry / "index.json").read_text())
        unchecked = [c["id"] for c in index["cards"] if c["id"] in published
                     and not (c["verification"]["sha256_ok"] and c["verification"]["fixture_ok"])]
        if unchecked:
            raise SystemExit(f"index lists published cards without a verified SHA-256 and fixture: {unchecked}")


if __name__ == "__main__":
    main()
