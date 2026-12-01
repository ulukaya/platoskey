"""BEIR embedding-migration evaluation (SciFact, NFCorpus) for linear keys.

Directions
----------
* ``query_to_old_index``: the document index stays encoded by the OLD model (untouched).
  Queries are encoded by the NEW model and mapped NEW -> OLD with the key.
  Key donor = new model, recipient = old model.
* ``doc_to_new_index``: documents encoded by the OLD model are mapped OLD -> NEW (no re-embedding
  of raw text); queries are encoded natively by the NEW model. Key donor = old, recipient = new.

Calibration uses an out-of-domain general-English corpus (``fancyzhx/ag_news`` or
``Salesforce/wikitext``) with exact-overlap removal against the eval corpus and queries
(asserted zero after filtering). 10% of calibration is held out to pick the ridge alpha;
eval queries never influence any fit or selection.

Metrics follow trec_eval conventions: nDCG@10 with linear gain (``rel / log2(rank + 1)``),
Recall@100 over qrels with ``score > 0``. Paired per-query bootstrap 95% CIs for the
difference vs ``old_native`` and ``new_native``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import math_ops as M
from ..cards import build_card, endpoint, slugify
from ..io import atomic_write_bytes, atomic_write_json, save_key

log = logging.getLogger("platoskey.embeddings")

DATASETS = {"scifact": "mteb/scifact", "nfcorpus": "mteb/nfcorpus"}
CALIB_SOURCES = {
    "ag_news": ("fancyzhx/ag_news", None, "train", "text"),
    "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
}
_BGE_Q = "Represent this sentence for searching relevant passages: "
# (substring of lowercased model id, query prefix, document prefix); first match wins.
PREFIX_RULES = [
    ("bge-m3", "", ""),
    ("e5-mistral", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ", ""),
    ("e5", "query: ", "passage: "),
    ("nomic-embed", "search_query: ", "search_document: "),
    ("bge-", _BGE_Q, ""),
    ("mxbai-embed", _BGE_Q, ""),
    ("snowflake-arctic-embed", _BGE_Q, ""),
]
DIRECTIONS = ("query_to_old_index", "doc_to_new_index")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass
class BeirData:
    name: str
    dataset_id: str
    corpus_ids: list[str]
    corpus_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]

    def hash(self) -> str:
        h = hashlib.sha256()
        for i, t in zip(self.corpus_ids, self.corpus_texts):
            h.update(f"d|{i}|{t}\n".encode())
        for i, t in zip(self.query_ids, self.query_texts):
            h.update(f"q|{i}|{t}\n".encode())
        h.update(json.dumps(self.qrels, sort_keys=True).encode())
        return h.hexdigest()


def _doc_text(title: str | None, text: str | None) -> str:
    title, text = (title or "").strip(), (text or "").strip()
    return f"{title} {text}".strip() if title else text  # BEIR convention: title + " " + text


def load_beir(name: str, split: str = "test") -> BeirData:
    """Load ``mteb/<name>`` (corpus/queries/default configs); fall back to ``BeIR/<name>`` + ``-qrels``."""
    from datasets import load_dataset

    errors = []
    try:
        repo = DATASETS.get(name, name)
        corpus = load_dataset(repo, "corpus", split="corpus")
        queries = load_dataset(repo, "queries", split="queries")
        qrels_ds = load_dataset(repo, "default", split=split)
        dataset_id = repo
    except Exception as e:
        errors.append(f"mteb: {e}")
        try:
            short = name.split("/")[-1]
            corpus = load_dataset(f"BeIR/{short}", "corpus", split="corpus")
            queries = load_dataset(f"BeIR/{short}", "queries", split="queries")
            qrels_ds = load_dataset(f"BeIR/{short}-qrels", split=split)
            dataset_id = f"BeIR/{short}"
        except Exception as e2:
            raise RuntimeError(f"could not load BEIR dataset {name}: {errors} / BeIR: {e2}") from e2
    qrels: dict[str, dict[str, int]] = {}
    for r in qrels_ds:
        s = int(r["score"])
        if s > 0:
            qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = s
    cids = [str(r["_id"]) for r in corpus]
    ctexts = [_doc_text(r.get("title"), r.get("text")) for r in corpus]
    qmap = {str(r["_id"]): r["text"] for r in queries}
    qids = sorted((q for q in qrels if q in qmap), key=lambda x: (len(x), x))
    return BeirData(name, dataset_id, cids, ctexts, qids, [qmap[q] for q in qids], {q: qrels[q] for q in qids})


def _norm_text(t: str) -> str:
    return " ".join(t.lower().split())


def load_calibration(source: str, n: int, exclude_texts: Sequence[str], seed: int = 0,
                     min_chars: int = 40, max_chars: int = 600) -> tuple[list[str], str, int]:
    """Deterministic out-of-domain calibration sample with exact-overlap removal (asserted)."""
    from datasets import load_dataset

    repo, cfg, split, col = CALIB_SOURCES[source]
    ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    texts = [t.strip() for t in ds[col] if t and min_chars <= len(t.strip()) <= max_chars and not t.strip().startswith("=")]
    texts = list(dict.fromkeys(texts))  # dedupe, keep order
    excl = {_norm_text(t) for t in exclude_texts}
    before = len(texts)
    texts = [t for t in texts if _norm_text(t) not in excl]
    n_removed = before - len(texts)
    rng = np.random.default_rng(seed)
    if len(texts) > n:
        texts = [texts[i] for i in np.sort(rng.choice(len(texts), n, replace=False))]
    assert not ({_norm_text(t) for t in texts} & excl), "calibration overlaps eval corpus/queries"
    dsid = f"{repo}:{cfg}" if cfg else repo
    return texts, dsid, n_removed


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def resolve_prompts(model_id: str, st_prompts: dict | None = None) -> dict:
    """How to encode queries and documents: ``{"query": {...}, "doc": {...}}`` with prefix or prompt_name."""
    # sentence-transformers >= 6 reports {"query": "", "document": ""} by default; empty = absent.
    prompts = {k: v for k, v in (st_prompts or {}).items() if v}
    out = {}
    for role, names in (("query", ("query", "retrieval.query")), ("doc", ("document", "passage", "retrieval.passage", "corpus"))):
        hit = next((n for n in names if n in prompts), None)
        if hit is not None:
            out[role] = {"prompt_name": hit, "prefix": prompts[hit]}
            if hit.startswith("retrieval."):
                out[role]["task"] = hit
            continue
        lid = model_id.lower()
        rule = next((r for r in PREFIX_RULES if r[0] in lid), None)
        out[role] = {"prompt_name": None, "prefix": (rule[1] if role == "query" else rule[2]) if rule else ""}
    return out


class Encoder:
    def __init__(self, model_id: str, device: str = "auto", trust_remote_code: bool = False,
                 query_prefix: str | None = None, doc_prefix: str | None = None, batch_size: int = 64,
                 max_seq_length: int | None = 512):
        from sentence_transformers import SentenceTransformer

        from .llm_factual import pick_device

        self.model_id = model_id
        self.device = pick_device(device)
        self.model = SentenceTransformer(model_id, device=self.device, trust_remote_code=trust_remote_code)
        if max_seq_length:
            self.model.max_seq_length = min(self.model.max_seq_length or max_seq_length, max_seq_length)
        self.prompts = resolve_prompts(model_id, getattr(self.model, "prompts", None))
        if query_prefix is not None:
            self.prompts["query"] = {"prompt_name": None, "prefix": query_prefix}
        if doc_prefix is not None:
            self.prompts["doc"] = {"prompt_name": None, "prefix": doc_prefix}
        self.batch_size = batch_size
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], role: str) -> np.ndarray:
        p = self.prompts[role]
        kw = {}
        if p.get("prompt_name"):
            kw["prompt_name"] = p["prompt_name"]
            if p.get("task"):
                kw["task"] = p["task"]
            inputs = list(texts)
        else:
            inputs = [p["prefix"] + t for t in texts]
        emb = self.model.encode(inputs, batch_size=self.batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False, **kw)
        return np.asarray(emb, dtype=np.float32)


def cached_encode(enc: Encoder, texts: Sequence[str], role: str, cache_dir: Path) -> np.ndarray:
    h = hashlib.sha256(json.dumps([enc.model_id, role, enc.prompts[role], list(texts)]).encode()).hexdigest()[:16]
    path = cache_dir / f"{slugify(enc.model_id)}-{role}-{h}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    t0 = time.time()
    E = enc.encode(texts, role)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, E)
    tmp.replace(path)
    log.info("encoded %d %s texts with %s in %.1fs", len(texts), role, enc.model_id, time.time() - t0)
    return E


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def retrieve_topk(Q: np.ndarray, D: np.ndarray, k: int = 100, chunk: int = 256) -> np.ndarray:
    Qn, Dn = M.l2_normalize(Q).astype(np.float32), M.l2_normalize(D).astype(np.float32)
    k = min(k, Dn.shape[0])
    out = np.empty((Qn.shape[0], k), dtype=np.int64)
    for s in range(0, Qn.shape[0], chunk):
        S = Qn[s:s + chunk] @ Dn.T
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
        out[s:s + chunk] = np.take_along_axis(part, order, 1)
    return out


def per_query_metrics(topk: np.ndarray, data: BeirData) -> dict[str, np.ndarray]:
    ndcg, rec = np.zeros(len(data.query_ids)), np.zeros(len(data.query_ids))
    for qi, q in enumerate(data.query_ids):
        rel = data.qrels[q]
        ranked = [data.corpus_ids[j] for j in topk[qi]]
        dcg = sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
        ndcg[qi] = dcg / idcg if idcg > 0 else 0.0
        rec[qi] = len(set(ranked[:100]) & set(rel)) / len(rel)
    return {"ndcg_at_10": ndcg, "recall_at_100": rec}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _mean_cos(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.mean(np.sum(M.l2_normalize(A) * M.l2_normalize(B), axis=1)))


def run_embeddings_eval(
    old_model: str,
    new_model: str,
    direction: str,
    out_dir: str | Path,
    *,
    dataset: str = "scifact",
    calib_source: str = "ag_news",
    n_calib: int = 10000,
    ridge_alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    device: str = "auto",
    batch_size: int = 64,
    seed: int = 0,
    n_boot: int = 2000,
    trust_remote_code: bool = False,
    old_query_prefix: str | None = None,
    old_doc_prefix: str | None = None,
    new_query_prefix: str | None = None,
    new_doc_prefix: str | None = None,
    author: str = "platoskey",
    repro_command: str | None = None,
    old_encoder: Encoder | None = None,
    new_encoder: Encoder | None = None,
    data: BeirData | None = None,
    calib_texts: list[str] | None = None,
) -> dict:
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    t0 = time.time()
    out = Path(out_dir)
    cache = out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    data = data or load_beir(dataset)
    if calib_texts is None:
        calib_texts, calib_id, n_overlap = load_calibration(calib_source, n_calib, data.corpus_texts + data.query_texts, seed)
    else:
        excl = {_norm_text(t) for t in data.corpus_texts + data.query_texts}
        before = len(calib_texts)
        calib_texts = [t for t in calib_texts if _norm_text(t) not in excl]
        calib_id, n_overlap = "custom", before - len(calib_texts)
    log.info("dataset %s: %d docs, %d queries; calibration %d texts (%d overlaps removed)",
             data.dataset_id, len(data.corpus_ids), len(data.query_ids), len(calib_texts), n_overlap)

    old = old_encoder or Encoder(old_model, device, trust_remote_code, old_query_prefix, old_doc_prefix, batch_size)
    new = new_encoder or Encoder(new_model, device, trust_remote_code, new_query_prefix, new_doc_prefix, batch_size)

    D_old = cached_encode(old, data.corpus_texts, "doc", cache)
    D_new = cached_encode(new, data.corpus_texts, "doc", cache)
    Q_old = cached_encode(old, data.query_texts, "query", cache)
    Q_new = cached_encode(new, data.query_texts, "query", cache)

    role = "query" if direction == "query_to_old_index" else "doc"
    donor, recip = (new, old) if direction == "query_to_old_index" else (old, new)
    C_src = cached_encode(donor, calib_texts, role, cache)
    C_tgt = cached_encode(recip, calib_texts, role, cache)
    perm = np.random.default_rng(seed).permutation(len(calib_texts))
    n_val = max(1, len(calib_texts) // 10)
    vi, ti = perm[:n_val], perm[n_val:]
    Xtr, Ytr, Xva, Yva = C_src[ti], C_tgt[ti], C_src[vi], C_tgt[vi]

    proc = M.fit_orthogonal_procrustes(Xtr, Ytr, normalize_in=True, normalize_out=True, scale=True)
    proc_nomu = M.FittedKey(dict(proc.tensors), [o for o in proc.apply_order if o != "add_mu_tgt"], proc.method,
                            rank=proc.rank, info=proc.info)
    ridge_val = {}
    for a in ridge_alphas:
        ridge_val[a] = _mean_cos(M.fit_ridge(Xtr, Ytr, alpha=a, normalize_in=True, normalize_out=True).apply(Xva), Yva)
    best_alpha = max(ridge_val, key=ridge_val.get)
    ridge = M.fit_ridge(Xtr, Ytr, alpha=best_alpha, normalize_in=True, normalize_out=True)
    shuf = M.fit_orthogonal_procrustes(Xtr, Ytr[np.random.default_rng(seed + 1).permutation(len(Ytr))],
                                       normalize_in=True, normalize_out=True, scale=True)
    keys = {"scaled_procrustes": proc, "scaled_procrustes_no_mu_tgt": proc_nomu, "ridge": ridge, "shuffled_control": shuf}
    val_cos = {k: _mean_cos(v.apply(Xva), Yva) for k, v in keys.items()}

    runs = {"old_native": (Q_old, D_old), "new_native": (Q_new, D_new)}
    for k, key in keys.items():
        runs[k] = (key.apply(Q_new), D_old) if direction == "query_to_old_index" else (Q_new, key.apply(D_old))
    metrics = {name: per_query_metrics(retrieve_topk(Q, D, 100), data) for name, (Q, D) in runs.items()}

    mean = {n: {m: float(v.mean()) for m, v in mm.items()} for n, mm in metrics.items()}
    ci_ndcg = {n: M.paired_bootstrap_ci(mm["ndcg_at_10"], np.zeros_like(mm["ndcg_at_10"]), n_boot, seed)[1:] for n, mm in metrics.items()}
    deltas = {}
    for n in keys:
        for ref in ("old_native", "new_native"):
            d, lo, hi = M.paired_bootstrap_ci(metrics[n]["ndcg_at_10"], metrics[ref]["ndcg_at_10"], n_boot, seed)
            deltas[f"{n}_vs_{ref}"] = {"delta": d, "ci_low": lo, "ci_high": hi}

    donor_id, recip_id = donor.model_id, recip.model_id
    card_id = slugify(f"{donor_id.split('/')[-1]}-to-{recip_id.split('/')[-1]}-{direction}-{data.name}")
    # raw per-query results
    rows = []
    for qi, q in enumerate(data.query_ids):
        rows.append({"query_id": q, **{f"{n}.{m}": float(metrics[n][m][qi]) for n in metrics for m in metrics[n]}})
    atomic_write_bytes(out / f"{card_id}.per_query.jsonl", "".join(json.dumps(r) + "\n" for r in rows).encode())
    score = mean["scaled_procrustes"]["ndcg_at_10"]
    dv_old = deltas["scaled_procrustes_vs_old_native"]
    dv_new = deltas["scaled_procrustes_vs_new_native"]
    fm = []
    if dv_old["ci_high"] < 0:
        fm.append(f"mapped retrieval is significantly worse than old_native (delta {dv_old['delta']:.3f})")
    if mean["shuffled_control"]["ndcg_at_10"] > 0.5 * score:
        fm.append("shuffled_control retains more than half of the mapped score")
    if mean["scaled_procrustes_no_mu_tgt"]["ndcg_at_10"] > score:
        fm.append("dropping add_mu_tgt improves retrieval")
    if mean["ridge"]["ndcg_at_10"] > score:
        fm.append("ridge outperforms scaled Procrustes on this pair")

    def ep(enc: Encoder) -> dict:
        p = enc.prompts[role]
        return endpoint(enc.model_id, enc.dim, "embedding", prefix=p.get("prefix") or None,
                        prompt_template=p.get("prompt_name"), normalize_input=True, token_position="pooled")

    card = build_card(
        card_id=card_id,
        track="embeddings",
        status="verified_original",
        title=f"{donor_id} -> {recip_id} ({direction}, {data.name})",
        summary=(f"nDCG@10 {score:.4f} vs old_native {mean['old_native']['ndcg_at_10']:.4f} / new_native "
                 f"{mean['new_native']['ndcg_at_10']:.4f} on {data.dataset_id} ({len(data.query_ids)} queries)."),
        direction=direction,
        regime="out_of_domain",
        donor=ep(donor),
        recipient=ep(recip),
        key=proc,
        calibration={"dataset_id": calib_id, "dataset_hash": hashlib.sha256("\n".join(calib_texts).encode()).hexdigest(),
                     "n_samples": int(len(ti)), "split_strategy": "out_of_domain; 90/10 fit/val (val selects ridge alpha)",
                     "leak_filtered": True, "outlier_filtered": False},
        evaluation={
            "dataset_id": data.dataset_id,
            "dataset_hash": data.hash(),
            "n_eval": len(data.query_ids),
            "primary_metric": "ndcg_at_10",
            "primary_metric_label": "nDCG@10 (BEIR test qrels)",
            "score": score,
            "ci_95": list(ci_ndcg["scaled_procrustes"]),
            "baselines": {k: mean[k]["ndcg_at_10"] for k in ("old_native", "new_native", "scaled_procrustes_no_mu_tgt", "ridge", "shuffled_control")},
            "secondary_metrics": {
                **{f"recall_at_100.{n}": mean[n]["recall_at_100"] for n in mean},
                "delta_vs_old_native": dv_old["delta"], "delta_vs_old_native_ci_low": dv_old["ci_low"],
                "delta_vs_old_native_ci_high": dv_old["ci_high"],
                "delta_vs_new_native": dv_new["delta"], "delta_vs_new_native_ci_low": dv_new["ci_low"],
                "delta_vs_new_native_ci_high": dv_new["ci_high"],
                "ridge_alpha": float(best_alpha), "calib_val_cosine": val_cos["scaled_procrustes"],
                "n_calib_overlap_removed": int(n_overlap), "n_docs": len(data.corpus_ids),
            },
            "repro_command": repro_command,
        },
        failure_modes=fm,
        author=author,
        notes=f"Per-query metrics: {card_id}.per_query.jsonl. Security: linear maps between embedding spaces weaken the assumption that stored embeddings cannot be inverted.",
    )
    card = save_key(out / f"{card_id}.safetensors", out / f"{card_id}.card.json", proc.tensors, card)
    summary = {"card_id": card_id, "direction": direction, "dataset": data.dataset_id, "metrics": mean,
               "ndcg_ci_95": {k: list(v) for k, v in ci_ndcg.items()}, "deltas": deltas, "ridge_val_cosine": {str(k): v for k, v in ridge_val.items()},
               "ridge_alpha": best_alpha, "val_cosine": val_cos, "n_calib": len(calib_texts), "calib_dataset": calib_id,
               "n_calib_overlap_removed": n_overlap, "prompts": {"old": old.prompts, "new": new.prompts},
               "seconds": round(time.time() - t0, 1)}
    atomic_write_json(out / f"{card_id}.summary.json", summary)
    return summary
