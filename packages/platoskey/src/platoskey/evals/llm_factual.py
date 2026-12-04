"""Factual-recall activation patching across causal LMs (donor -> recipient), with controls.

Pipeline (see :func:`run_llm_eval`):

1. Fact set: CounterFact (``NeelNanda/counterfact-tracing``; fallback ``azhx/counterfact``;
   offline fallback: a small curated capitals/continents/currencies set). Strict leak filter
   (answer text or answer token inside the subject or prompt), subject-disjoint
   train / val / test splits, SHA256 ``dataset_hash``.
2. Known-fact filtering per model: greedy continuation must start with the target answer
   (case/leading-space normalised, word boundary) under the regime's prompt format.
3. Residual-stream activations (decoder-block output, ``resid_post``) at the last token of the
   subject span, over candidate layers (default 0%-80% depth). Extraction and patching use the
   same forward hook, so the read point equals the write point.
4. Massive-activation outlier filter: facts whose activation norm exceeds ``5 x median`` at any
   candidate layer of either model are excluded (optional extra ``median + k*MAD`` rule via
   ``outlier_k_mad``; the would-be 5*MAD count is always logged in ``summary.json``).
5. Keys are fit on ``train`` (calibration) only, by default on the training facts both models
   recall, as in the original method. ``(l_donor, l_recip)`` is selected on ``val``
   only: a coarse grid, then every layer around its best cells. The card records how many cells
   tie with the pick within one standard error and whether the pick sits on the edge of the
   searched range (:func:`select_layers`). ``test`` is touched once, at the selected layers.
6. Test conditions on identical (A, B) pairs: ``transfer`` (mapped donor state of fact A patched
   into recipient prompt B), ``self_swap``, ``shuffled_control``, ``random_orthogonal``,
   ``mean_key``, ``unpatched``, and the key refit with the other global scale; plus
   ``miss_recovery`` (donor knows A, recipient does not) with its own shuffled and mean-key
   controls. ``miss_recovery`` counts every miss; it is not the "dark memory" rate of Cheng et
   al., which first keeps only misses the recipient demonstrably stores.
   95% CIs are clustered bootstrap over the target answer of A.

:func:`evaluate_llm_key` repeats step 6 for an existing key at its card's layers, without
fitting or searching; ``platoskey reproduce`` is built on it.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .. import math_ops as M
from ..cards import build_card, endpoint, slugify
from ..hub import attest_safety_check
from ..io import atomic_write_bytes, atomic_write_json, save_key
from ..reproduce import ReproduceError

log = logging.getLogger("platoskey.llm")

# Written to every card as ``protocol.harness``; evaluate_llm_key repeats only this protocol.
HARNESS = "platoskey.llm_factual/3"
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DATASET_SOURCES = {"platoskey/curated-wikidata-facts-v0": "curated"}
ALLOWED_REPRODUCE_DATASETS = frozenset({
    "NeelNanda/counterfact-tracing",
    "azhx/counterfact",
    "platoskey/curated-wikidata-facts-v0",
    "curated",
})

REGIME_FORMATS = {
    "base_to_base": ("raw", "raw"),
    "instruct_to_instruct_raw": ("raw", "raw"),
    "instruct_to_instruct_chat": ("chat", "chat"),
    "base_to_instruct": ("raw", "chat"),
    "instruct_to_base": ("chat", "raw"),
}
# Chat regime: the user turn carries only a generic instruction and the fact sentence is the assistant
# prefill, so the subject appears exactly once (a second, unpatched copy in the user turn would let the
# recipient copy the original subject and depress both self-swap and transfer).
CHAT_INSTRUCTION = "Complete the sentence you start in your reply with the correct fact."

# ---------------------------------------------------------------------------
# Fact set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    fact_id: str
    subject: str
    relation_id: str
    template: str  # contains "{}" for the subject
    prompt: str
    target: str
    source: str


# Offline fallback: unambiguous Wikidata-style facts (P36 capital, P30 continent, P38 currency).
_CURATED = {
    "P36": ("The capital city of {} is", {
        "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon",
        "Japan": "Tokyo", "China": "Beijing", "Russia": "Moscow", "Egypt": "Cairo", "Kenya": "Nairobi",
        "Canada": "Ottawa", "Australia": "Canberra", "Peru": "Lima", "Chile": "Santiago", "Norway": "Oslo",
        "Sweden": "Stockholm", "Finland": "Helsinki", "Poland": "Warsaw", "Austria": "Vienna",
        "Greece": "Athens", "Ireland": "Dublin", "Hungary": "Budapest", "Thailand": "Bangkok",
        "Turkey": "Ankara", "Iran": "Tehran", "Iraq": "Baghdad", "Argentina": "Buenos Aires",
        "Colombia": "Bogota", "Cuba": "Havana", "Denmark": "Copenhagen", "Belgium": "Brussels",
        "Netherlands": "Amsterdam", "Mexico": "Mexico City", "Brazil": "Brasilia", "India": "New Delhi",
        "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Nigeria": "Abuja", "Ethiopia": "Addis Ababa",
        "Ukraine": "Kyiv", "Romania": "Bucharest", "Czech Republic": "Prague", "Philippines": "Manila",
        "South Korea": "Seoul", "Saudi Arabia": "Riyadh", "Venezuela": "Caracas", "Morocco": "Rabat",
        "Kuwait": "Kuwait City", "Singapore": "Singapore", "Luxembourg": "Luxembourg",
    }),
    "P30": ("{} is a country located on the continent of", {
        "France": "Europe", "Germany": "Europe", "Italy": "Europe", "Spain": "Europe", "Norway": "Europe",
        "Japan": "Asia", "China": "Asia", "India": "Asia", "Vietnam": "Asia", "Thailand": "Asia",
        "Kenya": "Africa", "Nigeria": "Africa", "Ghana": "Africa", "Ethiopia": "Africa", "Morocco": "Africa",
        "Brazil": "South America", "Peru": "South America", "Chile": "South America",
        "Argentina": "South America", "Colombia": "South America", "Canada": "North America",
        "Mexico": "North America", "Cuba": "North America", "Poland": "Europe", "Sweden": "Europe",
    }),
    "P38": ("The official currency of {} is the", {
        "Japan": "yen", "India": "rupee", "Russia": "ruble", "Mexico": "peso", "Brazil": "real",
        "Poland": "zloty", "Sweden": "krona", "Thailand": "baht", "Vietnam": "dong", "Turkey": "lira",
        "South Korea": "won", "China": "renminbi", "Switzerland": "franc", "Hungary": "forint",
        "Indonesia": "rupiah", "Nigeria": "naira", "Ukraine": "hryvnia", "Israel": "shekel",
        "United Kingdom": "pound", "Germany": "euro", "France": "euro", "Italy": "euro",
    }),
}


def curated_facts() -> list[Fact]:
    out = []
    for rel, (tpl, table) in _CURATED.items():
        for subj, tgt in table.items():
            out.append(Fact(f"curated:{rel}:{slugify(subj)}", subj, rel, tpl, tpl.format(subj), tgt, "curated"))
    return out


def _from_neelnanda(row: dict, i: int) -> Fact | None:
    subj = (row.get("subject") or "").strip()
    tpl = row.get("relation") or ""
    tgt = (row.get("target_true") or "").strip()
    if not subj or "{}" not in tpl or not tgt:
        return None
    return Fact(f"cf:{i}", subj, row.get("relation_id", ""), tpl, tpl.format(subj), tgt, "NeelNanda/counterfact-tracing")


def _from_azhx(row: dict) -> Fact | None:
    rr = row.get("requested_rewrite")
    if isinstance(rr, str):
        rr = ast.literal_eval(rr)  # stored as a Python-literal string; literal_eval never executes code
    subj = (rr.get("subject") or "").strip()
    tpl = rr.get("prompt") or ""
    tgt = (rr.get("target_true", {}).get("str") or "").strip()
    if not subj or "{}" not in tpl or not tgt:
        return None
    return Fact(f"cf:{row.get('case_id')}", subj, rr.get("relation_id", ""), tpl, tpl.format(subj), tgt, "azhx/counterfact")


def load_counterfact(source: str = "auto") -> tuple[list[Fact], str]:
    """Return ``(facts, dataset_id)``. ``source``: auto | NeelNanda/counterfact-tracing | azhx/counterfact | curated."""
    if source == "curated":
        return curated_facts(), "platoskey/curated-wikidata-facts-v0"
    errors = []
    candidates = ["NeelNanda/counterfact-tracing", "azhx/counterfact"] if source == "auto" else [source]
    for name in candidates:
        try:
            from datasets import load_dataset

            ds = load_dataset(name, split="train")
            if name == "NeelNanda/counterfact-tracing":
                facts = [f for i, r in enumerate(ds) if (f := _from_neelnanda(r, i))]
            else:
                facts = [f for r in ds if (f := _from_azhx(r))]
            if facts:
                return facts, name
        except Exception as e:  # network / schema drift -> next candidate
            errors.append(f"{name}: {type(e).__name__}: {e}")
    if source != "auto":
        raise RuntimeError(f"could not load {source}: {errors}")
    log.warning("CounterFact unavailable (%s); using curated fallback facts", errors)
    return curated_facts(), "platoskey/curated-wikidata-facts-v0"


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "of", "and", "a", "an", "in", "on", "de", "la", "le", "von", "van", "der", "del", "da", "di", "du", "el", "st"}


def _norm(s: str) -> str:
    return " ".join(_WORD.findall(s.lower()))


def leak_reason(f: Fact) -> str | None:
    """Why ``f`` leaks its answer, or None. Checks normalised substring and content tokens."""
    t = _norm(f.target)
    if not t:
        return "empty_target"
    subj, prompt = _norm(f.subject), _norm(f.prompt)
    if re.search(rf"(^| ){re.escape(t)}( |$)", subj):
        return "answer_in_subject"
    if re.search(rf"(^| ){re.escape(t)}( |$)", prompt):
        return "answer_in_prompt"
    t_tokens = {w for w in t.split() if len(w) >= 3 and w not in _STOP}
    if t_tokens & set(subj.split()):
        return "answer_token_in_subject"
    if t_tokens & set(prompt.split()):
        return "answer_token_in_prompt"
    return None


def leak_filter(facts: Iterable[Fact]) -> tuple[list[Fact], list[tuple[Fact, str]]]:
    kept, dropped = [], []
    for f in facts:
        r = leak_reason(f)
        (dropped.append((f, r)) if r else kept.append(f))
    return kept, dropped


def canonical_subject(s: str) -> str:
    return " ".join(s.lower().split())


def subject_disjoint_split(
    facts: Sequence[Fact], fractions: tuple[float, float, float] = (0.5, 0.2, 0.3), salt: str = "platoskey-v0"
) -> dict[str, list[Fact]]:
    """Deterministic split keyed on SHA256(canonical subject); asserts zero subject overlap."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    c1, c2 = fractions[0], fractions[0] + fractions[1]
    splits: dict[str, list[Fact]] = {"train": [], "val": [], "test": []}
    for f in facts:
        h = hashlib.sha256(f"{salt}|{canonical_subject(f.subject)}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2**64
        splits["train" if u < c1 else "val" if u < c2 else "test"].append(f)
    assert_subject_disjoint(splits)
    return splits


def assert_subject_disjoint(splits: dict[str, Sequence[Fact]]) -> None:
    sets = {k: {canonical_subject(f.subject) for f in v} for k, v in splits.items()}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sets[names[i]] & sets[names[j]]
            assert not inter, f"subject overlap between {names[i]} and {names[j]}: {sorted(inter)[:5]}"


def dataset_hash(splits: dict[str, Sequence[Fact]]) -> str:
    rows = sorted(
        (split, f.fact_id, f.subject, f.relation_id, f.prompt, f.target) for split, fs in splits.items() for f in fs
    )
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


@dataclass
class FactSet:
    splits: dict[str, list[Fact]]
    dataset_id: str
    dataset_hash: str
    n_raw: int
    n_leak_dropped: int
    leak_reasons: dict[str, int]
    leak_examples: list[dict] = field(default_factory=list)


def load_or_build_factset(
    source: str = "auto",
    max_facts: int | None = 3000,
    fractions: tuple[float, float, float] = (0.5, 0.2, 0.3),
    seed: int = 0,
    facts: list[Fact] | None = None,
    dataset_id: str | None = None,
) -> FactSet:
    """Load facts, leak-filter, optionally subsample (deterministic), split by subject.

    ``seed`` also picks the split: seed 0 uses the default salt, any other seed its own, so
    replicate runs are scored on different train, validation and test subjects.
    """
    if facts is None:
        facts, dataset_id = load_counterfact(source)
    n_raw = len(facts)
    kept, dropped = leak_filter(facts)
    reasons: dict[str, int] = {}
    for _, r in dropped:
        reasons[r] = reasons.get(r, 0) + 1
    if max_facts is not None and len(kept) > max_facts:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(kept), size=max_facts, replace=False))
        kept = [kept[i] for i in idx]
    splits = subject_disjoint_split(kept, fractions, salt="platoskey-v0" if seed == 0 else f"platoskey-v0-seed{seed}")
    return FactSet(
        splits=splits,
        dataset_id=dataset_id or "custom",
        dataset_hash=dataset_hash(splits),
        n_raw=n_raw,
        n_leak_dropped=len(dropped),
        leak_reasons=reasons,
        leak_examples=[{"subject": f.subject, "prompt": f.prompt, "target": f.target, "reason": r} for f, r in dropped[:10]],
    )


def answer_matches(continuation: str, target: str) -> bool:
    """Greedy continuation starts with the target (case-insensitive, whitespace-normalised, word boundary)."""
    c = " ".join(continuation.strip().lower().split())
    t = " ".join(target.strip().lower().split())
    if not t or not c.startswith(t):
        return False
    return len(c) == len(t) or not c[len(t)].isalnum()


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str, dtype: str = "auto"):
    import torch

    if dtype == "auto":
        dtype = {"cuda": "bfloat16", "mps": "float16"}.get(device, "float32")
    return {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float32": torch.float32, "fp32": torch.float32}[dtype]


def resolved_revision(model_id: str, revision: str | None = None) -> str | None:
    """Commit SHA of the Hugging Face snapshot that ``from_pretrained(model_id, revision=revision)`` reads.

    ``None`` when the model did not come from the Hub cache (a local directory, an in-memory model).
    """
    if revision and _COMMIT.fullmatch(revision):
        return revision
    try:
        from huggingface_hub import try_to_load_from_cache

        for name in ("config.json", "modules.json"):
            path = try_to_load_from_cache(model_id, name, revision=revision)
            if isinstance(path, str) and _COMMIT.fullmatch(Path(path).parent.name):
                return Path(path).parent.name
    except (ImportError, ValueError, OSError):
        pass
    return None


def find_decoder_layers(model) -> list:
    import torch.nn as nn

    for path in ("model.layers", "model.language_model.layers", "model.model.layers", "transformer.h",
                 "gpt_neox.layers", "model.decoder.layers", "transformer.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return list(obj)
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and (name.endswith("layers") or name.endswith(".h")):
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise RuntimeError("could not locate decoder layers")
    return list(best)


class LM:
    """Thin wrapper: prompt formatting, subject-token location, hooked extraction/patching, greedy decode."""

    def __init__(self, model, tokenizer, model_id: str = "model", device: str = "cpu", revision: str | None = None):
        import torch

        self.torch = torch
        self.model = model.eval()
        self.tok = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.layers = find_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.d_model = int(getattr(model.config, "hidden_size", None) or model.config.n_embd)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token or self.tok.unk_token
        self.dtype = next(model.parameters()).dtype
        self._patch: dict | None = None
        self._capture: dict | None = None
        self._handles = [layer.register_forward_hook(self._make_hook(i)) for i, layer in enumerate(self.layers)]
        # transformers >= 5.2x renamed `past_key_values` -> `cache`; support both.
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"

    @classmethod
    def from_pretrained(cls, model_id: str, device: str = "auto", dtype: str = "auto", revision: str | None = None,
                        use_safetensors: bool | None = None, trust_remote_code: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = pick_device(device)
        tdtype = pick_dtype(device, dtype)
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
        if not getattr(tok, "is_fast", False):
            raise RuntimeError(f"{model_id}: a fast tokenizer (offset mapping) is required")
        weights = {} if use_safetensors is None else {"use_safetensors": use_safetensors}
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=tdtype,
                                                     trust_remote_code=trust_remote_code, **weights).to(device)
        return cls(model, tok, model_id=model_id, device=device, revision=resolved_revision(model_id, revision))

    # -- hooks --------------------------------------------------------------
    def _make_hook(self, idx: int) -> Callable:
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self._capture is not None and idx in self._capture["layers"]:
                rows, pos = self._capture["rows"], self._capture["pos"]
                self._capture["out"][idx] = h[rows, pos, :].detach().float().cpu().numpy()
            if self._patch is not None and self._patch["layer"] == idx and h.shape[1] > 1:
                rows, pos, vec = self._patch["rows"], self._patch["pos"], self._patch["vec"]
                h[rows, pos, :] = vec.to(h.dtype)
            return out

        return hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- prompts ------------------------------------------------------------
    def format(self, fact_prompt: str, fmt: str) -> tuple[str, bool]:
        """Return ``(text, add_special_tokens)``."""
        if fmt == "raw":
            return fact_prompt, True
        if fmt == "chat":
            if not getattr(self.tok, "chat_template", None):
                raise RuntimeError(f"{self.model_id} has no chat template; use a raw regime")
            msgs = [{"role": "user", "content": CHAT_INSTRUCTION}]
            try:
                prefix = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            except TypeError:
                prefix = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            if fact_prompt in prefix:
                raise AssertionError("chat prefix must not contain the fact prompt")
            return prefix + fact_prompt, False
        raise ValueError(f"unknown prompt format {fmt!r}")

    def encode(self, fact: Fact, fmt: str) -> tuple[list[int], int]:
        """Token ids and the index of the last token of the subject span (searched from the right)."""
        text, special = self.format(fact.prompt, fmt)
        enc = self.tok(text, add_special_tokens=special, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        start = text.rfind(fact.prompt)
        s0 = text.find(fact.subject, start if start >= 0 else 0)
        if s0 < 0:
            raise ValueError(f"subject {fact.subject!r} not found in prompt")
        s1 = s0 + len(fact.subject)
        idx = [i for i, (a, b) in enumerate(offsets) if a < s1 and b > s0 and b > a]
        if not idx:
            raise ValueError(f"no tokens cover subject {fact.subject!r}")
        return list(ids), idx[-1]

    def _batch(self, seqs: list[list[int]]):
        torch = self.torch
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        offs = []
        for i, s in enumerate(seqs):  # left padding
            ids[i, L - len(s):] = torch.tensor(s)
            mask[i, L - len(s):] = 1
            offs.append(L - len(s))
        return ids.to(self.device), mask.to(self.device), offs

    def run(
        self,
        seqs: list[list[int]],
        positions: list[int],
        capture_layers: Sequence[int] = (),
        patch_layer: int | None = None,
        patch_vecs: np.ndarray | None = None,
        max_new_tokens: int = 0,
    ) -> tuple[dict[int, np.ndarray], list[str]]:
        """One batch: prefill (with optional capture/patch at ``positions``) then greedy decode."""
        torch = self.torch
        ids, mask, offs = self._batch(seqs)
        rows = torch.arange(len(seqs), device=self.device)
        pos = torch.tensor([p + o for p, o in zip(positions, offs)], device=self.device)
        self._capture = {"layers": set(capture_layers), "rows": rows, "pos": pos, "out": {}} if capture_layers else None
        if patch_layer is not None:
            vec = torch.as_tensor(np.asarray(patch_vecs, dtype=np.float32), device=self.device)
            if vec.ndim == 1:
                vec = vec[None, :].expand(len(seqs), -1)
            self._patch = {"layer": patch_layer, "rows": rows, "pos": pos, "vec": vec}
        texts: list[str] = [""] * len(seqs)
        try:
            with torch.no_grad():
                pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=max_new_tokens > 1)
                captured = dict(self._capture["out"]) if self._capture else {}
                self._capture = None
                if max_new_tokens > 0:
                    gen = []
                    nxt = out.logits[:, -1, :].argmax(-1)
                    gen.append(nxt)
                    past = _get_cache(out)
                    last_pos = pos_ids[:, -1]
                    for _ in range(max_new_tokens - 1):
                        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                        last_pos = last_pos + 1
                        out = self.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=last_pos[:, None],
                                         use_cache=True, **{self._cache_kw: past})
                        past = _get_cache(out)
                        nxt = out.logits[:, -1, :].argmax(-1)
                        gen.append(nxt)
                    g = torch.stack(gen, 1).cpu().tolist()
                    texts = self.tok.batch_decode(g, skip_special_tokens=True)
        finally:
            self._patch = None
            self._capture = None
        return captured, texts


def _get_cache(out):
    c = getattr(out, "cache", None)
    return c if c is not None else getattr(out, "past_key_values", None)


def _target_len(lm: LM, target: str) -> int:
    return len(lm.tok(" " + target, add_special_tokens=False)["input_ids"])


def _batched(n: int, bs: int):
    for i in range(0, n, bs):
        yield slice(i, min(i + bs, n))


@dataclass
class Encoded:
    ids: list[list[int]]
    pos: list[int]


def encode_facts(lm: LM, facts: Sequence[Fact], fmt: str) -> Encoded:
    ids, pos = [], []
    for f in facts:
        i, p = lm.encode(f, fmt)
        ids.append(i)
        pos.append(p)
    return Encoded(ids, pos)


def generate(lm: LM, enc: Encoded, targets: Sequence[str], batch_size: int = 32, patch_layer: int | None = None,
             patch_vecs: np.ndarray | None = None, max_cap: int = 8) -> list[str]:
    outs: list[str] = []
    for sl in _batched(len(enc.ids), batch_size):
        mnt = min(max(_target_len(lm, t) for t in targets[sl]) + 1, max_cap)
        pv = None
        if patch_layer is not None:
            pv = patch_vecs if np.asarray(patch_vecs).ndim == 1 else np.asarray(patch_vecs)[sl]
        _, texts = lm.run(enc.ids[sl], enc.pos[sl], patch_layer=patch_layer, patch_vecs=pv, max_new_tokens=mnt)
        outs.extend(texts)
    return outs


def known_mask(lm: LM, facts: Sequence[Fact], enc: Encoded, batch_size: int = 32) -> tuple[np.ndarray, list[str]]:
    conts = generate(lm, enc, [f.target for f in facts], batch_size)
    return np.array([answer_matches(c, f.target) for c, f in zip(conts, facts)], dtype=bool), conts


def extract(lm: LM, enc: Encoded, layers: Sequence[int], batch_size: int = 32) -> dict[int, np.ndarray]:
    acc: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    for sl in _batched(len(enc.ids), batch_size):
        cap, _ = lm.run(enc.ids[sl], enc.pos[sl], capture_layers=layers)
        for l in layers:
            acc[l].append(cap[l])
    return {l: np.concatenate(v, 0).astype(np.float32) for l, v in acc.items()}


def candidate_layers(n_layers: int, lo: float = 0.0, hi: float = 0.8, stride: int = 1) -> list[int]:
    a = max(0, int(round(lo * (n_layers - 1))))
    b = min(n_layers - 1, int(round(hi * (n_layers - 1))))
    return list(range(a, b + 1, max(1, stride)))


def binomial_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / n)) if n else float("nan")


def select_layers(grid: Sequence[dict], layers_d: Sequence[int], layers_r: Sequence[int],
                  n_layers_d: int, n_layers_r: int) -> dict:
    """Pick the grid cell with the highest validation accuracy, and say how far to trust the pick.

    ``layers_within_1se`` counts cells within one standard error of the best one (itself
    included): above 1, validation cannot tell the pick from its runners-up. ``edges`` names each
    side whose selected layer is the first or last layer searched while the model has layers
    beyond it, so the best layer may lie outside the search.
    """
    best = min(grid, key=lambda c: (-c["val_transfer_accuracy"], c["l_donor"], c["l_recip"]))
    se = binomial_se(best["val_transfer_accuracy"], best["n"])
    within = sum(c["val_transfer_accuracy"] >= best["val_transfer_accuracy"] - se for c in grid)
    edges = []
    for side, layer, layers, n_layers in (("donor", best["l_donor"], layers_d, n_layers_d),
                                          ("recipient", best["l_recip"], layers_r, n_layers_r)):
        if layer == min(layers) and layer > 0:
            edges.append(f"{side}_lower")
        if layer == max(layers) and layer < n_layers - 1:
            edges.append(f"{side}_upper")
    return {"l_donor": best["l_donor"], "l_recip": best["l_recip"], "val_transfer_accuracy": best["val_transfer_accuracy"],
            "se": se, "layers_within_1se": int(within), "on_grid_edge": bool(edges), "edges": edges}


def outlier_exclusions(acts_by_model: Sequence[dict[int, np.ndarray]], ratio: float = 5.0, k_mad: float | None = None) -> tuple[np.ndarray, list[dict]]:
    """Mask of facts flagged as massive-activation outliers at any layer of any model."""
    n = next(iter(acts_by_model[0].values())).shape[0]
    mask = np.zeros(n, dtype=bool)
    stats = []
    for mi, acts in enumerate(acts_by_model):
        for l, A in acts.items():
            m, st = M.robust_outlier_mask(np.linalg.norm(A.astype(np.float64), axis=1), ratio=ratio, k_mad=k_mad)
            mask |= m
            if st["n_flagged"] or st["n_flagged_mad5"]:
                stats.append({"model": mi, "layer": l, **st})
    return mask, stats


def make_pairs(a_facts: Sequence[int], b_pool: Sequence[int], facts: Sequence[Fact], seed: int = 0) -> list[tuple[int, int]]:
    """For each A, a context B with the same relation, a different target and a different subject."""
    rng = np.random.default_rng(seed)
    by_rel: dict[str, list[int]] = {}
    for j in b_pool:
        by_rel.setdefault(facts[j].relation_id, []).append(j)
    pairs = []
    for i in a_facts:
        fa = facts[i]
        cands = [j for j in by_rel.get(fa.relation_id, []) if j != i and _norm(facts[j].target) != _norm(fa.target)
                 and canonical_subject(facts[j].subject) != canonical_subject(fa.subject)]
        if cands:
            pairs.append((i, int(cands[rng.integers(len(cands))])))
    return pairs


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _fit(method: str, X: np.ndarray, Y: np.ndarray, ridge_alpha: float, scale_mode: str = "norm_ratio") -> M.FittedKey:
    if method == "ridge":
        return M.fit_ridge(X, Y, alpha=ridge_alpha)
    return M.fit_orthogonal_procrustes(X, Y, scale=True, scale_mode=scale_mode)


def _test_pairs(facts: Sequence[Fact], te: Iterable[int], known_d: np.ndarray, known_r: np.ndarray,
                seed: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(jointly-known pairs, miss pairs)`` over the test indices ``te``, in the order both entry points use."""
    te = [int(i) for i in te]
    pool = [i for i in te if known_r[i]]
    joint = [i for i in te if known_d[i] and known_r[i]]
    misses = [i for i in te if known_d[i] and not known_r[i]]
    return make_pairs(joint, pool, facts, seed + 1), make_pairs(misses, pool, facts, seed + 2)


def _score_pairs(recip: LM, facts, enc_r: Encoded, pairs, layer, vecs, batch_size) -> tuple[np.ndarray, list[str]]:
    b_idx = [b for _, b in pairs]
    sub = Encoded([enc_r.ids[b] for b in b_idx], [enc_r.pos[b] for b in b_idx])
    targets = [facts[a].target for a, _ in pairs]
    conts = generate(recip, sub, targets, batch_size, patch_layer=layer, patch_vecs=vecs)
    return np.array([answer_matches(c, t) for c, t in zip(conts, targets)], dtype=bool), conts


def _score_unpatched(recip: LM, facts, enc_r: Encoded, pairs, batch_size) -> tuple[np.ndarray, list[str]]:
    b_idx = [b for _, b in pairs]
    sub = Encoded([enc_r.ids[b] for b in b_idx], [enc_r.pos[b] for b in b_idx])
    targets = [facts[a].target for a, _ in pairs]
    conts = generate(recip, sub, targets, batch_size)
    return np.array([answer_matches(c, t) for c, t in zip(conts, targets)], dtype=bool), conts


def run_llm_eval(
    donor_id: str,
    recipient_id: str,
    regime: str,
    out_dir: str | Path,
    *,
    source: str = "auto",
    max_facts: int | None = 3000,
    layer_min_frac: float = 0.0,
    layer_max_frac: float = 0.8,
    layer_stride: int = 2,
    refine_top: int = 3,
    max_val_pairs: int = 400,
    method: str = "scaled_procrustes",
    scale_mode: str = "norm_ratio",
    fit_facts: str = "jointly_known",
    ridge_alpha: float = 1.0,
    device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 32,
    seed: int = 0,
    n_boot: int = 2000,
    author: str = "platoskey",
    donor_variant: str | None = None,
    recipient_variant: str | None = None,
    donor_revision: str | None = None,
    recipient_revision: str | None = None,
    donor_lm: LM | None = None,
    recipient_lm: LM | None = None,
    factset: FactSet | None = None,
    repro_command: str | None = None,
    outlier_ratio: float = 5.0,
    outlier_k_mad: float | None = None,
    card_id: str | None = None,
) -> dict:
    """Run the full donor -> recipient factual patching eval. Returns the summary dict.

    ``layer_stride`` sets the coarse validation grid; the ``refine_top`` best coarse cells are then
    searched at every layer within one stride. ``scale_mode`` is the global scale of the published
    key (:func:`platoskey.math_ops.fit_orthogonal_procrustes`); the other mode is reported as a baseline.
    ``fit_facts`` is the calibration set: ``jointly_known`` (training facts both models recall, as in
    the original method) or ``all`` training facts; the other one is reported as a baseline too.
    """
    if regime not in REGIME_FORMATS:
        raise ValueError(f"regime must be one of {sorted(REGIME_FORMATS)}")
    if fit_facts not in ("jointly_known", "all"):
        raise ValueError("fit_facts must be jointly_known or all")
    if method not in ("scaled_procrustes", "ridge"):
        raise ValueError("method must be scaled_procrustes or ridge")
    if scale_mode not in M.SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {M.SCALE_MODES}")
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt_d, fmt_r = REGIME_FORMATS[regime]
    fs = factset or load_or_build_factset(source, max_facts=max_facts, seed=seed)
    facts: list[Fact] = [f for s in ("train", "val", "test") for f in fs.splits[s]]
    split_of = np.array([s for s in ("train", "val", "test") for _ in fs.splits[s]])
    log.info("facts: %s (dataset %s, hash %s)", {s: len(v) for s, v in fs.splits.items()}, fs.dataset_id, fs.dataset_hash[:12])

    donor = donor_lm or LM.from_pretrained(donor_id, device, dtype, revision=donor_revision)
    recip = recipient_lm or LM.from_pretrained(recipient_id, device, dtype, revision=recipient_revision)

    enc_d = encode_facts(donor, facts, fmt_d)
    enc_r = encode_facts(recip, facts, fmt_r)

    # 1) knowledge on every fact: val and test pairs need it, and so does the fit set
    vt = np.where(split_of != "train")[0]
    known_d, conts_d = known_mask(donor, facts, enc_d, batch_size)
    known_r, conts_r = known_mask(recip, facts, enc_r, batch_size)
    log.info("known: donor %d/%d, recipient %d/%d (val+test)", known_d[vt].sum(), len(vt), known_r[vt].sum(), len(vt))

    # 2) activations at candidate layers
    layers_d = candidate_layers(donor.n_layers, layer_min_frac, layer_max_frac)
    layers_r = candidate_layers(recip.n_layers, layer_min_frac, layer_max_frac)
    acts_d = extract(donor, enc_d, layers_d, batch_size)
    acts_r = extract(recip, enc_r, layers_r, batch_size)

    # 3) outliers
    outlier, outlier_stats = outlier_exclusions([acts_d, acts_r], ratio=outlier_ratio, k_mad=outlier_k_mad)
    n_out = {s: int((outlier & (split_of == s)).sum()) for s in ("train", "val", "test")}
    log.info("massive-activation outliers excluded: %s", n_out)
    ok = ~outlier

    va = np.where((split_of == "val") & ok)[0]
    te = np.where((split_of == "test") & ok)[0]

    def joint(idx):
        return [int(i) for i in idx if known_d[i] and known_r[i]]

    fit_sets = {"all": np.where((split_of == "train") & ok)[0]}
    fit_sets["jointly_known"] = np.array(joint(fit_sets["all"]), dtype=int)
    tr = fit_sets[fit_facts]
    if len(tr) < 2:
        raise RuntimeError(f"only {len(tr)} training facts to fit on; raise --max-facts or use --fit-facts all")

    val_pairs = make_pairs(joint(va), [i for i in va if known_r[i]], facts, seed)
    if len(val_pairs) > max_val_pairs:
        sel = np.random.default_rng(seed).choice(len(val_pairs), max_val_pairs, replace=False)
        val_pairs = [val_pairs[i] for i in sorted(sel)]
    test_pairs, miss_pairs = _test_pairs(facts, te, known_d, known_r, seed)
    if not val_pairs or not test_pairs:
        raise RuntimeError(f"not enough jointly-known pairs (val={len(val_pairs)}, test={len(test_pairs)}); raise --max-facts")

    # 4) layer selection on val only: coarse grid, then every layer around its best cells
    stride = max(1, layer_stride)
    a_val = [a for a, _ in val_pairs]
    cells: dict[tuple[int, int], dict] = {}

    def score_cell(ld: int, lr: int, stage: str) -> None:
        if (ld, lr) in cells:
            return
        cell_key = _fit(method, acts_d[ld][tr], acts_r[lr][tr], ridge_alpha, scale_mode)
        hits, _ = _score_pairs(recip, facts, enc_r, val_pairs, lr, cell_key.apply(acts_d[ld][a_val]), batch_size)
        acc = float(hits.mean())
        cells[(ld, lr)] = {"l_donor": ld, "l_recip": lr, "val_transfer_accuracy": acc, "n": len(val_pairs),
                           "se": binomial_se(acc, len(val_pairs)), "stage": stage}
        log.info("val grid (%s) l_d=%d l_r=%d acc=%.3f", stage, ld, lr, acc)

    for ld in layers_d[::stride]:
        for lr in layers_r[::stride]:
            score_cell(ld, lr, "coarse")
    if stride > 1:
        ranked = sorted(cells.values(), key=lambda c: (-c["val_transfer_accuracy"], c["l_donor"], c["l_recip"]))
        for top in ranked[:refine_top]:
            for ld in (l for l in layers_d if abs(l - top["l_donor"]) < stride):
                for lr in (l for l in layers_r if abs(l - top["l_recip"]) < stride):
                    score_cell(ld, lr, "refine")
    grid = list(cells.values())
    pick = select_layers(grid, layers_d, layers_r, donor.n_layers, recip.n_layers)
    ld, lr, val_acc = pick["l_donor"], pick["l_recip"], pick["val_transfer_accuracy"]
    atomic_write_json(out / "layer_grid.json", grid)
    # Self-swap at every recipient layer, on validation: how much the reference depends on where it is patched.
    self_by_layer = []
    for layer in layers_r:
        hits, _ = _score_pairs(recip, facts, enc_r, val_pairs, layer, acts_r[layer][a_val], batch_size)
        self_by_layer.append({"l_recip": layer, "val_self_swap": float(hits.mean()), "n": len(val_pairs)})
    self_at = {row["l_recip"]: row["val_self_swap"] for row in self_by_layer}
    self_best = max(self_by_layer, key=lambda row: row["val_self_swap"])

    # 5) held-out test at selected layers
    Xtr, Ytr = acts_d[ld][tr], acts_r[lr][tr]
    key = _fit(method, Xtr, Ytr, ridge_alpha, scale_mode)
    perm = np.random.default_rng(seed + 3).permutation(len(tr))
    key_shuf = _fit(method, Xtr, Ytr[perm], ridge_alpha, scale_mode)
    key_rand = M.fit_random_orthogonal(Xtr.shape[1], Ytr.shape[1], seed=seed + 4, X=Xtr, Y=Ytr, scale_mode=scale_mode)
    mu = M.fit_mean_key(Ytr)
    a_idx = [a for a, _ in test_pairs]
    Xa = acts_d[ld][a_idx]
    conditions = {
        "transfer": key.apply(Xa),
        "self_swap": acts_r[lr][a_idx],
        "shuffled_control": key_shuf.apply(Xa),
        "random_orthogonal": key_rand.apply(Xa),
        "mean_key": mu,
    }
    if method == "scaled_procrustes":
        other = next(m for m in M.SCALE_MODES if m != scale_mode)
        conditions[f"{other}_scale"] = _fit(method, Xtr, Ytr, ridge_alpha, other).apply(Xa)
    other_fit = "all" if fit_facts == "jointly_known" else "jointly_known"
    if len(fit_sets[other_fit]) >= 2:
        rows_fit = fit_sets[other_fit]
        conditions["fit_all_facts" if other_fit == "all" else "fit_known_facts"] = _fit(
            method, acts_d[ld][rows_fit], acts_r[lr][rows_fit], ridge_alpha, scale_mode).apply(Xa)
    results: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    clusters = np.array([_norm(facts[a].target) for a in a_idx])
    for name, vecs in conditions.items():
        hits, conts = _score_pairs(recip, facts, enc_r, test_pairs, lr, vecs, batch_size)
        results[name] = hits
        rows += _rows("test", name, test_pairs, facts, hits, conts, ld, lr)
    hits, conts = _score_unpatched(recip, facts, enc_r, test_pairs, batch_size)
    results["unpatched"] = hits
    rows += _rows("test", "unpatched", test_pairs, facts, hits, conts, ld, lr)
    miss: dict[str, np.ndarray] = {}
    if miss_pairs:
        Xm = acts_d[ld][[a for a, _ in miss_pairs]]
        for name, vecs in (("transfer", key.apply(Xm)), ("shuffled_control", key_shuf.apply(Xm)), ("mean_key", mu)):
            miss[name], conts = _score_pairs(recip, facts, enc_r, miss_pairs, lr, vecs, batch_size)
            rows += _rows("test", f"miss_recovery_{name}", miss_pairs, facts, miss[name], conts, ld, lr)
    # knowledge rows (auditable)
    for i in vt:
        rows.append({"split": str(split_of[i]), "condition": "knowledge", "fact_id": facts[i].fact_id,
                     "subject": facts[i].subject, "target": facts[i].target, "donor_known": bool(known_d[i]),
                     "recipient_known": bool(known_r[i]), "donor_continuation": conts_d[i],
                     "recipient_continuation": conts_r[i], "outlier": bool(outlier[i])})

    ci = {k: M.clustered_bootstrap_ci(v.astype(float), clusters, n_boot=n_boot, seed=seed) for k, v in results.items()}
    acc = {k: float(v.mean()) for k, v in results.items()}
    miss_n = len(miss_pairs)
    miss_k = int(miss["transfer"].sum()) if miss_n else 0
    miss_rate = {name: float(hits.mean()) for name, hits in miss.items()}

    raw_path = out / "results.jsonl"
    atomic_write_bytes(raw_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())

    # 6) key + card
    dv = donor_variant or _guess_variant(donor_id)
    rv = recipient_variant or _guess_variant(recipient_id)
    card_id = card_id or slugify(f"{donor_id.split('/')[-1]}-l{ld}-to-{recipient_id.split('/')[-1]}-l{lr}-{regime}-counterfact")
    tok_pos = "subject_last_token"
    baselines = [c for c in results if c != "transfer"]
    card = build_card(
        card_id=card_id,
        track="llm",
        status="verified_original",
        title=f"{donor_id} L{ld} -> {recipient_id} L{lr} factual patch ({regime})",
        summary=(f"Held-out transfer accuracy {acc['transfer']:.3f} on {len(test_pairs)} subject-disjoint test pairs "
                 f"(self-swap {acc['self_swap']:.3f}, shuffled {acc['shuffled_control']:.3f}, "
                 f"random-orthogonal {acc['random_orthogonal']:.3f}, mean-key {acc['mean_key']:.3f})."),
        direction="donor_to_recipient_patch",
        regime=regime,
        donor=endpoint(donor_id, donor.d_model, dv, layer=ld, hook="resid_post", token_position=tok_pos,
                       prompt_template=fmt_d, dtype=str(donor.dtype).replace("torch.", ""), revision=donor.revision),
        recipient=endpoint(recipient_id, recip.d_model, rv, layer=lr, hook="resid_post", token_position=tok_pos,
                           prompt_template=fmt_r, dtype=str(recip.dtype).replace("torch.", ""), revision=recip.revision),
        key=key,
        calibration={"dataset_id": fs.dataset_id, "dataset_hash": fs.dataset_hash, "n_samples": int(len(tr)),
                     "split_strategy": ("subject_disjoint_sha256(train=0.5,val=0.2,test=0.3); fit on "
                                        + ("train facts both models recall" if fit_facts == "jointly_known" else "all train facts")
                                        + "; layers selected on val"),
                     "leak_filtered": True, "outlier_filtered": True},
        evaluation={
            "dataset_id": fs.dataset_id,
            "dataset_hash": fs.dataset_hash,
            "n_eval": len(test_pairs),
            "primary_metric": "transfer_accuracy",
            "primary_metric_label": "Held-out patched transfer accuracy (greedy answer match)",
            "score": acc["transfer"],
            "ci_95": list(ci["transfer"]),
            "baselines": {k: acc[k] for k in baselines},
            "secondary_metrics": {
                "miss_recovery": miss_rate.get("transfer"), "miss_recovery_k": miss_k, "miss_recovery_n": miss_n,
                "miss_recovery_shuffled_control": miss_rate.get("shuffled_control"),
                "miss_recovery_mean_key": miss_rate.get("mean_key"),
                "val_transfer_accuracy": val_acc, "n_val_pairs": len(val_pairs),
                "l_donor": ld, "l_recip": lr, "n_layer_grid": len(grid),
                "layers_within_1se": pick["layers_within_1se"], "selected_layer_on_grid_edge": pick["on_grid_edge"],
                "scale_mode": scale_mode if method == "scaled_procrustes" else None,
                "fit_facts": fit_facts, "n_train_all": int(len(fit_sets["all"])),
                "val_self_swap_at_selected": self_at[lr], "val_self_swap_best": self_best["val_self_swap"],
                "val_self_swap_best_layer": self_best["l_recip"],
                "n_leak_dropped": fs.n_leak_dropped, "n_outliers_dropped": int(outlier.sum()),
                "self_swap_ci_low": ci["self_swap"][0], "self_swap_ci_high": ci["self_swap"][1],
                "n_target_clusters": int(len(set(clusters))),
                "protocol.harness": HARNESS, "protocol.seed": seed, "protocol.max_facts": max_facts or 0,
                "protocol.layer_min_frac": layer_min_frac, "protocol.layer_max_frac": layer_max_frac,
                "protocol.outlier_ratio": outlier_ratio, "protocol.outlier_k_mad": outlier_k_mad,
            },
            "repro_command": repro_command,
        },
        failure_modes=_failure_modes(acc, ci, pick),
        author=author,
        notes=(f"Raw per-fact outcomes: {raw_path.name}; layer grid: layer_grid.json; method={method}. "
               f"{pick['layers_within_1se']} of {len(grid)} layer pairs score within one standard error of the "
               "selected pair on validation, so the selected layers are one good choice, not a measured optimum."),
    )
    st_path = out / f"{card_id}.safetensors"
    card = save_key(st_path, out / f"{card_id}.card.json", key.tensors, card)
    summary = {
        "card_id": card_id, "regime": regime, "l_donor": ld, "l_recip": lr, "val_transfer_accuracy": val_acc,
        "layer_selection": {**pick, "searched": {"donor": layers_d, "recipient": layers_r}, "n_cells": len(grid)},
        "scale_mode": scale_mode, "fit_facts": fit_facts, "seed": seed,
        "revisions": {"donor": donor.revision, "recipient": recip.revision},
        "self_swap_by_layer": self_by_layer,
        "accuracy": acc, "ci_95": ci,
        "miss_recovery": {"k": miss_k, "n": miss_n, "rate": miss_rate.get("transfer"),
                          "controls": {k: v for k, v in miss_rate.items() if k != "transfer"}},
        "n": {"train_calib": int(len(tr)), "train_all": int(len(fit_sets["all"])), "val_pairs": len(val_pairs),
              "test_pairs": len(test_pairs)},
        "known": {"donor": int(known_d[vt].sum()), "recipient": int(known_r[vt].sum()), "of": int(len(vt))},
        "outliers": {"per_split": n_out, "stats": outlier_stats},
        "leak": {"dropped": fs.n_leak_dropped, "reasons": fs.leak_reasons, "examples": fs.leak_examples},
        "dataset": {"id": fs.dataset_id, "hash": fs.dataset_hash, "n_raw": fs.n_raw,
                    "splits": {s: len(v) for s, v in fs.splits.items()}},
        "seconds": round(time.time() - t0, 1),
    }
    atomic_write_json(out / "summary.json", summary)
    return summary


def _rows(split, cond, pairs, facts, hits, conts, ld, lr):
    return [{
        "split": split, "condition": cond, "fact_a_id": facts[a].fact_id, "subject_a": facts[a].subject,
        "target_a": facts[a].target, "fact_b_id": facts[b].fact_id, "subject_b": facts[b].subject,
        "target_b": facts[b].target, "relation_id": facts[a].relation_id, "l_donor": ld, "l_recip": lr,
        "continuation": c, "correct": bool(h),
    } for (a, b), h, c in zip(pairs, hits, conts)]


def _guess_variant(model_id: str) -> str:
    n = model_id.lower()
    return "instruct" if any(t in n for t in ("instruct", "-it", "chat", "-sft")) else "base"


def _failure_modes(acc: dict, ci: dict, pick: dict) -> list[str]:
    fm = []
    lo = ci["transfer"][0]
    for c in ("shuffled_control", "random_orthogonal", "mean_key"):
        if acc[c] >= lo:
            fm.append(f"transfer CI lower bound {lo:.3f} does not exceed {c} ({acc[c]:.3f})")
    if acc["transfer"] < 0.5 * acc["self_swap"]:
        fm.append("transfer recovers less than half of self-swap accuracy")
    if pick["on_grid_edge"]:
        fm.append(f"selected layers sit on the edge of the searched range ({', '.join(pick['edges'])}); "
                  "a better layer may lie outside it")
    return fm


def evaluate_llm_key(
    card: dict,
    key,
    out_dir: str | Path,
    *,
    donor_lm: LM | None = None,
    recipient_lm: LM | None = None,
    factset: FactSet | None = None,
    device: str = "auto",
    dtype: str = "auto",
    batch_size: int = 32,
    n_boot: int = 2000,
) -> dict:
    """Score an existing key under its card's protocol: nothing is fitted and no layer is searched.

    Rebuilds the fact set and stops unless its hash equals the card's, loads both models at the
    card's pinned commits (safetensors only, no remote code), and repeats the held-out test at
    the card's layers on the test split. Only test facts are run, so the outlier filter takes its
    median over the test split rather than over all facts.
    """
    ev = card["evaluation"]
    sm = ev.get("secondary_metrics") or {}
    if card.get("track") != "llm" or sm.get("protocol.harness") != HARNESS:
        raise ReproduceError(f"this card does not record the {HARNESS} harness protocol, so there is nothing to repeat")
    fmt_d, fmt_r = REGIME_FORMATS[card["regime"]]
    ld, lr, seed = int(card["donor"]["layer"]), int(card["recipient"]["layer"]), int(sm["protocol.seed"])
    if factset is None:
        dataset_id = ev.get("dataset_id")
        if dataset_id not in ALLOWED_REPRODUCE_DATASETS:
            raise ReproduceError(
                f"refusing to load unapproved dataset {dataset_id!r}; allowed: {sorted(ALLOWED_REPRODUCE_DATASETS)}")
        fs = load_or_build_factset(_DATASET_SOURCES.get(dataset_id, dataset_id),
                                   max_facts=int(sm["protocol.max_facts"]) or None, seed=seed)
    else:
        fs = factset
    if fs.dataset_hash != ev.get("dataset_hash"):
        raise ReproduceError(f"dataset_hash mismatch: the card evaluated {ev.get('dataset_hash')}, "
                             f"this machine rebuilt {fs.dataset_hash}")

    lms = {"donor": donor_lm, "recipient": recipient_lm}
    if None in lms.values():
        for side, args in attest_safety_check(card).items():
            lms[side] = lms[side] or LM.from_pretrained(
                args["pretrained_model_name_or_path"], device, dtype, revision=args["revision"],
                use_safetensors=args["use_safetensors"], trust_remote_code=args["trust_remote_code"])
    donor, recip = lms["donor"], lms["recipient"]

    facts = fs.splits["test"]
    enc_d, enc_r = encode_facts(donor, facts, fmt_d), encode_facts(recip, facts, fmt_r)
    known_d, _ = known_mask(donor, facts, enc_d, batch_size)
    known_r, _ = known_mask(recip, facts, enc_r, batch_size)
    lo, hi = float(sm["protocol.layer_min_frac"]), float(sm["protocol.layer_max_frac"])
    acts_d = extract(donor, enc_d, candidate_layers(donor.n_layers, lo, hi), batch_size)
    acts_r = extract(recip, enc_r, candidate_layers(recip.n_layers, lo, hi), batch_size)
    outlier, _ = outlier_exclusions([acts_d, acts_r], ratio=float(sm["protocol.outlier_ratio"]),
                                    k_mad=sm.get("protocol.outlier_k_mad"))
    test_pairs, _ = _test_pairs(facts, np.where(~outlier)[0], known_d, known_r, seed)
    if not test_pairs:
        raise ReproduceError("no test pair is known to both models on this machine")

    a_idx = [a for a, _ in test_pairs]
    results: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for name, vecs in (("transfer", key.apply(acts_d[ld][a_idx])), ("self_swap", acts_r[lr][a_idx])):
        results[name], conts = _score_pairs(recip, facts, enc_r, test_pairs, lr, vecs, batch_size)
        rows += _rows("test", name, test_pairs, facts, results[name], conts, ld, lr)
    results["unpatched"], conts = _score_unpatched(recip, facts, enc_r, test_pairs, batch_size)
    rows += _rows("test", "unpatched", test_pairs, facts, results["unpatched"], conts, ld, lr)
    clusters = np.array([_norm(facts[a].target) for a in a_idx])
    ci = M.clustered_bootstrap_ci(results["transfer"].astype(float), clusters, n_boot=n_boot, seed=seed)

    log_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    atomic_write_bytes(Path(out_dir) / "results.jsonl", log_bytes)
    return {
        "harness": HARNESS, "score": float(results["transfer"].mean()), "ci_95": list(ci), "n_eval": len(test_pairs),
        "log": "results.jsonl", "log_sha256": hashlib.sha256(log_bytes).hexdigest(),
        "details": {"self_swap": float(results["self_swap"].mean()), "unpatched": float(results["unpatched"].mean()),
                    "known": {"donor": int(known_d.sum()), "recipient": int(known_r.sum()), "of": len(facts)},
                    "n_outliers_dropped": int(outlier.sum()), "dtype": str(recip.dtype).replace("torch.", ""),
                    "revisions": {"donor": donor.revision, "recipient": recip.revision}},
    }
