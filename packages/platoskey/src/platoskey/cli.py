"""platoskey command-line interface."""

from __future__ import annotations

import json
import logging
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
import numpy as np

from . import math_ops as M
from .cards import build_card, endpoint, slugify
from .hub import (
    AttestSafetyError,
    DEFAULT_HUB_URL,
    HubError,
    attest_safety_check,
    pull_key,
    push_hf_link,
    push_key,
    save_token,
    submit_attestation,
)
from .io import KeyLoadError, KeyVerificationError, atomic_write_json, load_card, load_key, save_key, verify_card_file
from .reproduce import ReproduceError, reproduce_key
from .schema import SCHEMA_VERSION


def _repro() -> str:
    return "platoskey " + " ".join(shlex.quote(a) for a in sys.argv[1:])


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-v", "--verbose", is_flag=True, help="Log progress to stderr.")
@click.version_option(package_name="platoskey")
def main(verbose: bool) -> None:
    """Fit, verify, load and evaluate cross-model linear maps (Key Card v0)."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


@main.command()
@click.argument("card", type=click.Path(exists=True, dir_okay=False))
@click.option("--json", "as_json", is_flag=True, help="Print the report as JSON.")
def verify(card: str, as_json: bool) -> None:
    """Validate CARD (.card.json): schema, weights SHA256 and numerical I/O fixture."""
    rep = verify_card_file(card)
    if as_json:
        click.echo(json.dumps(rep, indent=2))
    else:
        click.echo(f"card:     {rep['card']}")
        click.echo(f"schema:   {'ok' if not rep['schema_errors'] else 'FAIL'}")
        for e in rep["schema_errors"]:
            click.echo(f"  - {e}")
        if "weights_error" in rep:
            click.echo(f"weights:  {rep['weights_error']}")
        if rep["sha256_ok"] is not None:
            click.echo(f"sha256:   {'ok' if rep['sha256_ok'] else 'MISMATCH'}")
        if rep["fixture_ok"] is not None:
            click.echo(f"fixture:  {'ok' if rep['fixture_ok'] else 'FAIL'} ({rep['fixture_message']})")
        click.echo("VERIFIED" if rep["ok"] else "NOT VERIFIED")
    sys.exit(0 if rep["ok"] else 1)


@main.command()
@click.option("--src", "src", required=True, type=click.Path(exists=True), help="Donor/source vectors .npy (n, d_x).")
@click.option("--tgt", "tgt", required=True, type=click.Path(exists=True), help="Recipient/target vectors .npy (n, d_y).")
@click.option("--out", "out_prefix", required=True, help="Output prefix; writes <out>.safetensors and <out>.card.json.")
@click.option("--method", type=click.Choice(["scaled_procrustes", "orthogonal_procrustes", "ridge"]), default="scaled_procrustes")
@click.option("--alpha", type=float, default=1.0, show_default=True, help="Ridge lambda.")
@click.option("--rank", type=int, default=None, help="Optional SVD rank truncation (Procrustes).")
@click.option("--normalize-in/--no-normalize-in", default=False)
@click.option("--normalize-out/--no-normalize-out", default=False)
@click.option("--center/--no-center", default=True)
@click.option("--target-mean/--no-target-mean", default=True, help="Include add_mu_tgt.")
@click.option("--holdout", type=float, default=0.1, show_default=True, help="Fraction held out for the reported fit metric.")
@click.option("--id", "card_id", default=None)
@click.option("--title", default=None)
@click.option("--track", type=click.Choice(["llm", "embeddings", "vision"]), default="embeddings")
@click.option("--direction", default="encoder_swap", show_default=True)
@click.option("--regime", default=None)
@click.option("--donor-model", default="unknown-donor")
@click.option("--recipient-model", default="unknown-recipient")
@click.option("--donor-variant", default="embedding")
@click.option("--recipient-variant", default="embedding")
@click.option("--status", type=click.Choice(["author_reported", "failed_or_limited"]), default="author_reported")
@click.option("--author", default="platoskey")
@click.option("--seed", type=int, default=0)
def fit(src, tgt, out_prefix, method, alpha, rank, normalize_in, normalize_out, center, target_mean, holdout,
        card_id, title, track, direction, regime, donor_model, recipient_model, donor_variant, recipient_variant,
        status, author, seed) -> None:
    """Fit a key from paired .npy arrays and write .safetensors + .card.json."""
    X = np.load(src, allow_pickle=False)
    Y = np.load(tgt, allow_pickle=False)
    if X.shape[0] != Y.shape[0]:
        raise click.UsageError(f"row mismatch: {X.shape} vs {Y.shape}")
    perm = np.random.default_rng(seed).permutation(X.shape[0])
    n_ho = int(round(holdout * X.shape[0])) if 0 < holdout < 1 else 0
    ho, tr = perm[:n_ho], perm[n_ho:]

    def _fit(Xf, Yf):
        if method == "ridge":
            return M.fit_ridge(Xf, Yf, alpha=alpha, center=center, normalize_in=normalize_in,
                               normalize_out=normalize_out, add_target_mean=target_mean)
        return M.fit_orthogonal_procrustes(Xf, Yf, center=center, normalize_in=normalize_in, normalize_out=normalize_out,
                                           scale=method == "scaled_procrustes", add_target_mean=target_mean, rank=rank)

    key = _fit(X[tr], Y[tr])
    Xe, Ye = (X[ho], Y[ho]) if n_ho else (X[tr], Y[tr])
    Yt = M.l2_normalize(Ye) if normalize_out else np.asarray(Ye, dtype=np.float64)
    Ytr_t = M.l2_normalize(Y[tr]) if normalize_out else np.asarray(Y[tr], dtype=np.float64)

    def r2(P):  # 1 - SSE / SST around the *training* target mean: mean_key scores ~0 by construction
        return float(1.0 - np.sum((P - Yt) ** 2) / np.sum((Yt - Ytr_t.mean(0)) ** 2))

    def cos(P):
        return float(np.mean(np.sum(M.l2_normalize(P) * M.l2_normalize(Yt), 1)))

    shuf = _fit(X[tr], Y[tr][np.random.default_rng(seed + 1).permutation(len(tr))])
    rnd = M.fit_random_orthogonal(X.shape[1], Y.shape[1], seed=seed + 2, X=X[tr], Y=Y[tr])
    mean_pred = np.broadcast_to(Ytr_t.mean(0), Yt.shape)
    score = r2(key.apply(Xe))
    cid = card_id or slugify(f"{donor_model.split('/')[-1]}-to-{recipient_model.split('/')[-1]}-{method}")
    card = build_card(
        card_id=cid, track=track, status=status, title=title or f"{donor_model} -> {recipient_model} ({method})",
        direction=direction, regime=regime,
        donor=endpoint(donor_model, X.shape[1], donor_variant, normalize_input=normalize_in),
        recipient=endpoint(recipient_model, Y.shape[1], recipient_variant),
        key=key,
        calibration={"dataset_id": Path(src).name, "n_samples": int(len(tr)),
                     "split_strategy": f"random {1 - holdout:.2f}/{holdout:.2f} fit/holdout" if n_ho else "in-sample",
                     "leak_filtered": None, "outlier_filtered": False},
        evaluation={"dataset_id": f"{Path(src).name}+{Path(tgt).name}", "n_eval": int(len(Xe)),
                    "primary_metric": "holdout_r2" if n_ho else "insample_r2",
                    "primary_metric_label": "R^2 of mapped vs target vectors", "score": score,
                    "baselines": {"mean_key": r2(mean_pred), "shuffled_control": r2(shuf.apply(Xe)),
                                  "random_orthogonal": r2(rnd.apply(Xe))},
                    "secondary_metrics": {"mean_cosine": cos(key.apply(Xe)), "mean_cosine.mean_key": cos(mean_pred)},
                    "repro_command": _repro()},
        author=author,
    )
    out = Path(out_prefix)
    card = save_key(out.with_name(out.name + ".safetensors"), out.with_name(out.name + ".card.json"), key.tensors, card)
    click.echo(json.dumps({"id": card["id"], "method": key.method, "apply_order": key.apply_order,
                           "score": score, "baselines": card["evaluation"]["baselines"],
                           "card": str(out.with_name(out.name + ".card.json"))}, indent=2))


@main.command()
@click.option("--key", "key_path", required=True, type=click.Path(exists=True), help=".card.json, .safetensors or .npz")
@click.option("--in", "in_path", required=True, type=click.Path(exists=True), help="Input vectors .npy")
@click.option("--out", "out_path", required=True, type=click.Path(), help="Output .npy")
@click.option("--orientation", type=click.Choice(["row_vector_xW", "col_vector_Wx"]), default=None, help="Override (third-party keys).")
@click.option("--apply-order", default=None, help="Comma-separated op list override (third-party keys).")
@click.option("--no-verify", is_flag=True, help="Skip card SHA256/fixture verification.")
def transform(key_path, in_path, out_path, orientation, apply_order, no_verify) -> None:
    """Apply a key to .npy vectors."""
    try:
        key = load_key(key_path, verify=not no_verify, matrix_orientation=orientation,
                       apply_order=apply_order.split(",") if apply_order else None)
    except (KeyLoadError, KeyVerificationError) as e:
        raise click.ClickException(str(e))
    X = np.load(in_path, allow_pickle=False)
    Y = key.apply(X).astype(np.float32)
    tmp = Path(out_path).with_suffix(".tmp.npy")
    np.save(tmp, Y)
    tmp.replace(out_path)
    for w in key.warnings:
        click.echo(f"warning: {w}", err=True)
    click.echo(json.dumps({"source_format": key.source_format, "apply_order": key.apply_order,
                           "matrix_orientation": key.matrix_orientation, "in_shape": list(X.shape),
                           "out_shape": list(Y.shape), "verified": key.verified}))


@main.command("eval-llm")
@click.option("--donor", required=True, help="HF model id of the donor LM.")
@click.option("--recipient", required=True, help="HF model id of the recipient LM.")
@click.option("--regime", required=True, type=click.Choice(["base_to_base", "instruct_to_instruct_raw", "instruct_to_instruct_chat", "base_to_instruct", "instruct_to_base"]))
@click.option("--out-dir", required=True, type=click.Path(file_okay=False))
@click.option("--dataset", "source", default="auto", show_default=True, help="auto | NeelNanda/counterfact-tracing | azhx/counterfact | curated")
@click.option("--max-facts", type=int, default=3000, show_default=True, help="Facts kept after the leak filter; 0 keeps all.")
@click.option("--layer-min-frac", type=float, default=0.0, show_default=True)
@click.option("--layer-max-frac", type=float, default=0.8, show_default=True)
@click.option("--layer-stride", type=int, default=2, show_default=True, help="Stride of the coarse layer grid.")
@click.option("--refine-top", type=int, default=3, show_default=True, help="Best coarse cells searched at every layer within one stride.")
@click.option("--max-val-pairs", type=int, default=400, show_default=True)
@click.option("--method", type=click.Choice(["scaled_procrustes", "ridge"]), default="scaled_procrustes")
@click.option("--scale-mode", type=click.Choice(list(M.SCALE_MODES)), default="norm_ratio", show_default=True,
              help="Global scale of the published key; the other mode is reported as a baseline.")
@click.option("--fit-facts", type=click.Choice(["jointly_known", "all"]), default="jointly_known", show_default=True,
              help="Training facts the key is fit on; the other set is reported as a baseline.")
@click.option("--ridge-alpha", type=float, default=1.0)
@click.option("--donor-revision", default=None, help="Hugging Face revision of the donor (the loaded commit is recorded either way).")
@click.option("--recipient-revision", default=None)
@click.option("--id", "card_id", default=None, help="Card id and file stem (default: derived from models, layers and regime).")
@click.option("--device", default="auto")
@click.option("--dtype", default="auto", help="auto | float16 | bfloat16 | float32")
@click.option("--batch-size", type=int, default=32)
@click.option("--seed", type=int, default=0)
@click.option("--outlier-ratio", type=float, default=5.0, show_default=True, help="Exclude facts with activation norm > ratio x median.")
@click.option("--outlier-k-mad", type=float, default=None, help="Also exclude norm > median + k*MAD (off by default).")
@click.option("--author", default="platoskey")
def eval_llm(donor, recipient, regime, out_dir, source, max_facts, layer_min_frac, layer_max_frac, layer_stride,
             refine_top, max_val_pairs, method, scale_mode, fit_facts, ridge_alpha, donor_revision, recipient_revision, card_id,
             device, dtype, batch_size, seed, outlier_ratio, outlier_k_mad, author) -> None:
    """Factual-recall patching eval (val-selected layers, held-out test, controls)."""
    from .evals.llm_factual import run_llm_eval

    summary = run_llm_eval(donor, recipient, regime, out_dir, source=source, max_facts=max_facts or None,
                           layer_min_frac=layer_min_frac, layer_max_frac=layer_max_frac, layer_stride=layer_stride,
                           refine_top=refine_top, max_val_pairs=max_val_pairs, method=method, scale_mode=scale_mode,
                           fit_facts=fit_facts,
                           ridge_alpha=ridge_alpha, donor_revision=donor_revision, recipient_revision=recipient_revision,
                           card_id=card_id, device=device, dtype=dtype, batch_size=batch_size, seed=seed, author=author,
                           repro_command=_repro(), outlier_ratio=outlier_ratio, outlier_k_mad=outlier_k_mad)
    click.echo(json.dumps({k: summary[k] for k in ("card_id", "l_donor", "l_recip", "layer_selection", "accuracy", "ci_95",
                                                   "miss_recovery", "n")}, indent=2))


@main.command("eval-embeddings")
@click.option("--old-model", required=True, help="Model that encoded the existing index.")
@click.option("--new-model", required=True, help="Model being migrated to.")
@click.option("--direction", required=True, type=click.Choice(["query_to_old_index", "doc_to_new_index"]))
@click.option("--out-dir", required=True, type=click.Path(file_okay=False))
@click.option("--dataset", default="scifact", show_default=True, help="scifact | nfcorpus | <hf repo>")
@click.option("--calib", "calib_source", type=click.Choice(["ag_news", "wikitext", "index_sample"]), default="ag_news", show_default=True,
              help="Calibration texts: an out-of-domain corpus, or documents sampled from the index itself.")
@click.option("--n-calib", type=int, default=10000, show_default=True)
@click.option("--calib-sweep", default="", help="Comma-separated smaller calibration sizes for learning_curve.json.")
@click.option("--mean-variant", type=click.Choice(["auto", "with", "without"]), default="auto", show_default=True,
              help="Whether the published key adds the target mean; auto: with it for documents, without it for queries.")
@click.option("--device", default="auto")
@click.option("--batch-size", type=int, default=64)
@click.option("--seed", type=int, default=0)
@click.option("--trust-remote-code", is_flag=True)
@click.option("--old-query-prefix", default=None)
@click.option("--old-doc-prefix", default=None)
@click.option("--new-query-prefix", default=None)
@click.option("--new-doc-prefix", default=None)
@click.option("--old-revision", default=None, help="Hugging Face revision of the old model (the loaded commit is recorded either way).")
@click.option("--new-revision", default=None)
@click.option("--cache-dir", default=None, type=click.Path(file_okay=False), help="Share encoded vectors between runs (default: <out-dir>/cache).")
@click.option("--id", "card_id", default=None, help="Card id and file stem (default: derived from models, direction and dataset).")
@click.option("--author", default="platoskey")
def eval_embeddings(old_model, new_model, direction, out_dir, dataset, calib_source, n_calib, calib_sweep, mean_variant, device, batch_size,
                    seed, trust_remote_code, old_query_prefix, old_doc_prefix, new_query_prefix, new_doc_prefix,
                    old_revision, new_revision, cache_dir, card_id, author) -> None:
    """BEIR migration eval (query_to_old_index or doc_to_new_index)."""
    from .evals.embeddings_beir import run_embeddings_eval

    try:
        sweep = [int(n) for n in calib_sweep.split(",") if n.strip()]
    except ValueError:
        raise click.UsageError("--calib-sweep takes comma-separated integers")
    s = run_embeddings_eval(old_model, new_model, direction, out_dir, dataset=dataset, calib_source=calib_source,
                            n_calib=n_calib, calib_sweep=sweep, mean_variant=mean_variant, device=device,
                            batch_size=batch_size, seed=seed,
                            trust_remote_code=trust_remote_code, old_query_prefix=old_query_prefix,
                            old_doc_prefix=old_doc_prefix, new_query_prefix=new_query_prefix,
                            new_doc_prefix=new_doc_prefix, old_revision=old_revision, new_revision=new_revision,
                            cache_dir=cache_dir, card_id=card_id, author=author, repro_command=_repro())
    click.echo(json.dumps({k: s[k] for k in ("card_id", "direction", "dataset", "regime", "metrics", "variant",
                                             "deltas", "ridge_alpha")}, indent=2))


def _index_entry(card: dict, rel: str, rep: dict) -> dict:
    return {**card, "card_path": rel, "verification": {
        "schema_ok": not rep["schema_errors"], "sha256_ok": rep["sha256_ok"], "fixture_ok": rep["fixture_ok"]}}


@main.command("build-index")
@click.option("--cards-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--out", "out_path", required=True, type=click.Path(dir_okay=False))
@click.option("--require-weights/--allow-missing-weights", default=False, show_default=True,
              help="Fail when a card names a local safetensors file that is missing. Cards that point at a URL or "
                   "carry no weights are unaffected; weights that are present are always fully verified.")
def build_index(cards_dir, out_path, require_weights) -> None:
    """Aggregate every *.card.json under CARDS_DIR into an index, validating each card."""
    root = Path(cards_dir)
    entries, failures, seen = [], [], {}
    for p in sorted(root.rglob("*.card.json")):
        rel = p.relative_to(root).as_posix()
        rep = verify_card_file(p)
        if rep["schema_errors"]:
            failures.append(f"{rel}: schema: {rep['schema_errors']}")
            continue
        card = load_card(p)
        if "weights_error" in rep:
            tr = card["transform"]
            local = tr.get("tensor_format", "safetensors") == "safetensors" and "://" not in (tr.get("artifact_url") or "")
            if require_weights and local:
                failures.append(f"{rel}: {rep['weights_error']}")
                continue
        elif not rep["ok"]:
            failures.append(f"{rel}: sha256_ok={rep['sha256_ok']} fixture={rep['fixture_message']}")
            continue
        if card["id"] in seen:
            failures.append(f"{rel}: duplicate id {card['id']!r} (also {seen[card['id']]})")
            continue
        seen[card["id"]] = rel
        entries.append(_index_entry(card, rel, rep))
    if failures:
        for f in failures:
            click.echo(f"INVALID {f}", err=True)
        raise click.ClickException(f"{len(failures)} card(s) failed validation; index not written")
    entries.sort(key=lambda c: c["id"])
    index = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_version": SCHEMA_VERSION,
        "n_cards": len(entries),
        "cards": entries,
    }
    atomic_write_json(out_path, index)
    click.echo(f"wrote {out_path} ({len(entries)} cards)")


@main.command("login")
@click.option("--hub", "hub_url", default=DEFAULT_HUB_URL, envvar="PLATOSKEY_HUB_URL", help="Hub origin URL.")
@click.option("--token", default=None, help="Personal access token (plk_...). Prompted securely if omitted.")
def login(hub_url: str | None, token: str | None) -> None:
    """Save a hub access token (mode 0600, scoped to this hub origin)."""
    tok = token or click.prompt("Paste access token (plk_...)", hide_input=True)
    try:
        path = save_token(tok.strip(), hub_url=hub_url)
    except HubError as e:
        raise click.ClickException(str(e))
    click.echo(f"saved credentials to {path}")


@main.command("pull")
@click.argument("slug")
@click.option("--hub", "hub_url", default=DEFAULT_HUB_URL, envvar="PLATOSKEY_HUB_URL", help="Hub origin URL.")
@click.option("--cache-dir", default=None, type=click.Path(file_okay=False))
def pull(slug: str, hub_url: str | None, cache_dir: str | None) -> None:
    """Pull and verify a key (owner/name) from the hub into the local cache."""
    try:
        key = pull_key(slug, hub_url=hub_url, cache_dir=cache_dir)
    except (HubError, KeyVerificationError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(f"pulled {slug} -> {key.path}")


@main.command("push")
@click.argument("card", type=click.Path(exists=True, dir_okay=False))
@click.option("--weights", default=None, type=click.Path(exists=True, dir_okay=False), help="Path to .safetensors weights (default: sibling of card).")
@click.option("--link", "hf_url", default=None, help="Register an external Hugging Face .safetensors URL instead of uploading.")
@click.option("--name", default=None, help="Key slug name on the hub (defaults to card id).")
@click.option("--hub", "hub_url", default=DEFAULT_HUB_URL, envvar="PLATOSKEY_HUB_URL", help="Hub origin URL.")
def push(card: str, weights: str | None, hf_url: str | None, name: str | None, hub_url: str | None) -> None:
    """Verify locally and publish a key card (and weights or HF link) to the hub."""
    try:
        if hf_url:
            res = push_hf_link(hf_url, card, hub_url=hub_url, name=name)
        else:
            res = push_key(card, weights_path=weights, hub_url=hub_url, name=name)
    except (HubError, KeyVerificationError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(json.dumps(res, indent=2))


@main.command("reproduce")
@click.argument("target")
@click.option("--out-dir", default=None, type=click.Path(file_okay=False), help="Where to write the per-example log (default: ./reproductions/<name>).")
@click.option("--attest", "do_attest", is_flag=True, help="Report the measured score to the hub (needs a token with the attest scope).")
@click.option("--hub", "hub_url", default=DEFAULT_HUB_URL, envvar="PLATOSKEY_HUB_URL", help="Hub origin URL (required when TARGET is owner/name).")
@click.option("--cache-dir", default=None, type=click.Path(file_okay=False))
@click.option("--device", default="auto")
@click.option("--dtype", default="auto", help="auto | float16 | bfloat16 | float32 (LLM keys)")
@click.option("--batch-size", type=int, default=None)
def reproduce(target: str, out_dir: str | None, do_attest: bool, hub_url: str | None, cache_dir: str | None, device: str,
              dtype: str, batch_size: int | None) -> None:
    """Repeat a key's held-out evaluation on this machine and compare with its card.

    TARGET is owner/name on the hub, or a local .card.json. Nothing is fitted: the published
    key is scored at the card's pinned model revisions, with safetensors weights and no remote
    code. Exits 0 when the measured score is inside the card's 95% interval, 1 otherwise.
    """
    import platform

    from . import __version__

    local = Path(target).is_file()
    if do_attest and local:
        raise click.UsageError("--attest reports to the hub, so TARGET must be owner/name, not a local file")
    try:
        key = load_key(target, verify=True) if local else pull_key(target, hub_url=hub_url, cache_dir=cache_dir)
        out = Path(out_dir) if out_dir else Path("reproductions") / key.card["id"]
        report = reproduce_key(key, out, device=device, dtype=dtype, batch_size=batch_size)
        if do_attest:
            report["attestation"] = submit_attestation(
                slug=target, score=report["score"], n_eval=report["n_eval"], artifact_sha256=report["artifact_sha256"],
                evaluator=f"platoskey/{__version__}",
                env={"python": platform.python_version(), "platform": platform.platform(),
                     "harness": report["harness"], "log_sha256": report["log_sha256"]},
                hub_url=hub_url,
            )
    except (HubError, ReproduceError, KeyLoadError, KeyVerificationError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(json.dumps(report, indent=2))
    sys.exit(0 if report["within_interval"] else 1)


@main.command("attest")
@click.argument("slug")
@click.option("--score", required=True, type=float, help="Independently reproduced primary metric score.")
@click.option("--n-eval", required=True, type=int, help="Number of held-out evaluation examples.")
@click.option("--evaluator", default="platoskey/0.1.0", show_default=True)
@click.option("--hub", "hub_url", default=DEFAULT_HUB_URL, envvar="PLATOSKEY_HUB_URL", help="Hub origin URL.")
@click.option("--cache-dir", default=None, type=click.Path(file_okay=False))
def attest(slug: str, score: float, n_eval: int, evaluator: str, hub_url: str | None, cache_dir: str | None) -> None:
    """Submit a score you measured yourself for a pulled key (after checking its safety pins).

    For keys evaluated with a platoskey harness, `platoskey reproduce SLUG --attest` measures the
    score and submits it in one step.
    """
    import platform
    try:
        key = pull_key(slug, hub_url=hub_url, cache_dir=cache_dir)
        attest_safety_check(key.card)
        sha = key.card["transform"]["artifact_sha256"]
        res = submit_attestation(
            slug=slug,
            score=score,
            n_eval=n_eval,
            artifact_sha256=sha,
            evaluator=evaluator,
            env={"python": platform.python_version(), "platform": platform.platform()},
            hub_url=hub_url,
        )
    except (HubError, AttestSafetyError, KeyVerificationError, ValueError) as e:
        raise click.ClickException(str(e))
    click.echo(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
