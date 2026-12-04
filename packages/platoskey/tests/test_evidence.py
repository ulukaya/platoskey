"""End-to-end checks of the evaluation protocol on deterministic stand-in models.

``ToyLM`` and ``FakeEncoder`` implement the interfaces the harnesses use (``LM`` and ``Encoder``)
without torch, so the full pipelines run in a second: fit, layer search, controls, card, and the
evaluate-only path that ``platoskey reproduce`` is built on.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from platoskey import math_ops as M
from platoskey.cli import main
from platoskey.evals import embeddings_beir as E
from platoskey.evals import llm_factual as L
from platoskey.io import load_card, load_key
from platoskey.schema import validate_card


def rng(seed=0):
    return np.random.default_rng(seed)


def _code(text: str, k: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    v = np.random.default_rng(seed).standard_normal(k)
    return v / np.linalg.norm(v)


# --------------------------------------------------------------------------- scale mode

@pytest.mark.parametrize("dx,dy", [(24, 24), (16, 32)])
def test_norm_ratio_scale_recovers_an_exact_map(dx, dy):
    X = rng(2).standard_normal((400, dx)) * 3 + 0.5
    Q = M.random_semi_orthogonal(dx, dy, seed=7)
    Y = 2.5 * X @ Q + rng(9).standard_normal(dy) * 4
    key = M.fit_orthogonal_procrustes(X, Y, scale_mode="norm_ratio")
    assert key.info["scale_mode"] == "norm_ratio"
    assert key.tensors["scale"][0] == pytest.approx(2.5, rel=1e-9)
    np.testing.assert_allclose(key.apply(X), Y, atol=1e-8)


def test_norm_ratio_scale_is_the_frobenius_ratio_and_not_smaller_than_least_squares():
    X = rng(0).standard_normal((300, 12)) + 1.0
    Y = X @ M.random_semi_orthogonal(12, 20, 3) * 1.7 + rng(1).standard_normal((300, 20))  # noisy targets
    ls = M.fit_orthogonal_procrustes(X, Y)
    nr = M.fit_orthogonal_procrustes(X, Y, scale_mode="norm_ratio")
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    assert nr.tensors["scale"][0] == pytest.approx(np.linalg.norm(Yc) / np.linalg.norm(Xc))
    assert ls.info["scale_mode"] == "least_squares" and ls.tensors["scale"][0] < nr.tensors["scale"][0]
    np.testing.assert_allclose(ls.tensors["W"], nr.tensors["W"])  # same rotation, only the scale differs
    ctl = M.fit_random_orthogonal(12, 20, seed=1, X=X, Y=Y, scale_mode="norm_ratio")
    assert ctl.tensors["scale"][0] == pytest.approx(nr.tensors["scale"][0])
    with pytest.raises(ValueError, match="scale_mode"):
        M.fit_orthogonal_procrustes(X, Y, scale_mode="bogus")


def test_procrustes_survives_the_default_svd_not_converging(monkeypatch):
    X, Y = rng(0).standard_normal((40, 64)), rng(1).standard_normal((40, 48))  # fewer samples than dimensions
    expected = M.fit_orthogonal_procrustes(X, Y, scale_mode="norm_ratio")

    def no_convergence(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", no_convergence)
    key = M.fit_orthogonal_procrustes(X, Y, scale_mode="norm_ratio")
    assert key.tensors["scale"][0] == pytest.approx(expected.tensors["scale"][0])
    np.testing.assert_allclose(key.apply(X), expected.apply(X), atol=1e-8)


def test_saving_the_same_key_always_writes_the_same_bytes(tmp_path):
    from platoskey.cards import build_card, endpoint
    from platoskey.io import save_key

    key = M.fit_orthogonal_procrustes(rng(0).standard_normal((60, 6)), rng(1).standard_normal((60, 5)))
    card = build_card(card_id="same-key", track="embeddings", status="author_reported", title="t", direction="encoder_swap",
                      donor=endpoint("org/a", 6, "embedding"), recipient=endpoint("org/b", 5, "embedding"), key=key,
                      evaluation={"dataset_id": "d", "primary_metric": "m", "score": 1.0, "baselines": {}}, author="tests")
    hashes = {save_key(tmp_path / f"{i}.safetensors", tmp_path / f"{i}.card.json", key.tensors, card)["transform"]["artifact_sha256"]
              for i in range(24)}
    assert len(hashes) == 1
    assert load_key(tmp_path / "0.card.json").metadata == {"platoskey_card_id": "same-key", "schema_version": "0.1.0"}


# --------------------------------------------------------------------------- layer selection

def _cells(accs: dict, n: int = 100) -> list[dict]:
    return [{"l_donor": ld, "l_recip": lr, "val_transfer_accuracy": a, "n": n, "se": L.binomial_se(a, n)}
            for (ld, lr), a in accs.items()]


def test_select_layers_reports_ties_and_search_edges():
    grid = _cells({(4, 3): 0.20, (6, 3): 0.47, (8, 3): 0.50, (4, 5): 0.20, (6, 5): 0.30, (8, 5): 0.44})
    sel = L.select_layers(grid, layers_d=[4, 5, 6, 7, 8], layers_r=[3, 4, 5], n_layers_d=28, n_layers_r=24)
    assert (sel["l_donor"], sel["l_recip"]) == (8, 3)
    assert sel["se"] == pytest.approx(0.05)
    assert sel["layers_within_1se"] == 2  # (8, 3) and (6, 3); (8, 5) is more than one SE below
    assert sel["on_grid_edge"] is True and sel["edges"] == ["donor_upper", "recipient_lower"]


def test_select_layers_does_not_flag_the_models_own_first_and_last_layers():
    grid = _cells({(0, 23): 0.6, (2, 23): 0.3, (0, 21): 0.3, (2, 21): 0.3})
    sel = L.select_layers(grid, layers_d=[0, 1, 2], layers_r=[21, 22, 23], n_layers_d=28, n_layers_r=24)
    assert (sel["l_donor"], sel["l_recip"]) == (0, 23)
    assert sel["on_grid_edge"] is False and sel["edges"] == [] and sel["layers_within_1se"] == 1


# --------------------------------------------------------------------------- toy LLM pair

K = 32  # dimension of the code every toy model shares


class ToyLM:
    """Stand-in for ``L.LM``.

    At layer ``l`` the state at the subject token is ``3 * code(subject) @ R_l + mu_l`` plus noise
    that grows with the distance from layer ``best``. Decoding a patched state reads back the
    nearest code, less reliably the further the patched layer is from ``best``, and answers with
    that subject's target. A subject in ``unknown`` has an unusable own state and is answered
    wrongly unpatched, but can still be decoded from a patched state.
    """

    def __init__(self, facts, model_id: str, d: int, seed: int, best: int, n_layers: int = 8, unknown=()):
        self.model_id, self.d_model, self.n_layers, self.dtype, self.device = model_id, d, n_layers, "float32", "cpu"
        self.revision = hashlib.sha1(model_id.encode()).hexdigest()
        self.best = best
        self.facts = list(facts)
        self.index = {f.fact_id: i for i, f in enumerate(self.facts)}
        self.unknown = {self.index[f.fact_id] for f in unknown}
        self.codes = np.stack([_code(f.subject, K) for f in self.facts])
        g = rng(seed)
        self.R = [M.random_semi_orthogonal(K, d, seed * 100 + l) for l in range(n_layers)]
        self.mu = [g.standard_normal(d) for _ in range(n_layers)]
        self.states = []
        for l in range(n_layers):
            S = 3.0 * self.codes @ self.R[l] + self.mu[l] + 0.8 * abs(l - best) * g.standard_normal((len(self.facts), d))
            for i in self.unknown:
                S[i] = self.mu[l] + g.standard_normal(d)
            self.states.append(S)

    def tok(self, text, add_special_tokens=False):
        return {"input_ids": [0]}

    def encode(self, fact, fmt):
        return [self.index[fact.fact_id]], 0

    def decode(self, v, layer: int) -> str:
        v = np.asarray(v, dtype=np.float32)
        readout_noise = rng(int.from_bytes(hashlib.sha256(v.tobytes()).digest()[:8], "big")).standard_normal(K)
        c = (v.astype(np.float64) - self.mu[layer]) @ self.R[layer].T / 3.0 + 0.25 * abs(layer - self.best) * readout_noise
        sims = self.codes @ (c / max(np.linalg.norm(c), 1e-12))
        j = int(sims.argmax())
        return f" {self.facts[j].target}" if sims[j] > 0.5 else " zzz"

    def run(self, seqs, positions, capture_layers=(), patch_layer=None, patch_vecs=None, max_new_tokens=0):
        idx = [s[0] for s in seqs]
        cap = {l: self.states[l][idx].astype(np.float32) for l in capture_layers}
        texts = [""] * len(idx)
        if max_new_tokens > 0:
            for row, i in enumerate(idx):
                if patch_layer is None:
                    texts[row] = " zzz" if i in self.unknown else f" {self.facts[i].target}"
                else:
                    v = np.asarray(patch_vecs)
                    texts[row] = self.decode(v if v.ndim == 1 else v[row], patch_layer)
        return cap, texts


def toy_facts(n=360):
    relations = [("P1", "{} lives in"), ("P2", "{} works for"), ("P3", "{} is made of")]
    out = []
    for i in range(n):
        rel, tpl = relations[i % 3]
        out.append(L.Fact(f"toy:{i}", f"Subject{i}", rel, tpl, tpl.format(f"Subject{i}"), f"Answer{rel}x{(i // 3) % 8}", "toy"))
    return out


@pytest.fixture(scope="module")
def toy():
    facts = toy_facts()
    fs = L.load_or_build_factset(facts=facts, dataset_id="toy/facts", max_facts=None)
    ordered = [f for s in ("train", "val", "test") for f in fs.splits[s]]
    donor = ToyLM(ordered, "toy/donor", 48, seed=1, best=3)
    recip = ToyLM(ordered, "toy/recipient", 40, seed=2, best=2, unknown=[f for i, f in enumerate(ordered) if i % 5 == 0])
    return fs, donor, recip


@pytest.fixture(scope="module")
def toy_run(toy, tmp_path_factory):
    fs, donor, recip = toy
    out = tmp_path_factory.mktemp("toy-llm")
    summary = L.run_llm_eval("toy/donor", "toy/recipient", "base_to_base", out, donor_lm=donor, recipient_lm=recip,
                             factset=fs, n_boot=200, card_id="toy-key", author="tests")
    return out, summary


def test_llm_eval_finds_the_functional_layers_and_reports_the_search(toy_run, toy):
    out, summary = toy_run
    _, donor, recip = toy
    card = load_card(out / "toy-key.card.json")
    assert validate_card(card) == []
    assert (card["donor"]["layer"], card["recipient"]["layer"]) == (3, 2)  # donor layer 3 is off the stride-2 grid
    assert card["donor"]["revision"] == donor.revision and card["recipient"]["revision"] == recip.revision
    ev = card["evaluation"]
    assert ev["score"] > 0.9 and ev["baselines"]["self_swap"] > 0.9
    assert max(ev["baselines"][c] for c in ("shuffled_control", "random_orthogonal", "mean_key", "unpatched")) < 0.3
    assert "least_squares_scale" in ev["baselines"]
    sm = ev["secondary_metrics"]
    # The key is fit only on training facts both models recall; the fit on all of them is a baseline.
    assert sm["fit_facts"] == "jointly_known" and "fit_all_facts" in ev["baselines"]
    assert card["calibration"]["n_samples"] == summary["n"]["train_calib"] < summary["n"]["train_all"]
    # Self-swap is also scored at every recipient layer (on validation), to show how the reference depends on the layer.
    by_layer = {row["l_recip"]: row["val_self_swap"] for row in summary["self_swap_by_layer"]}
    assert sorted(by_layer) == summary["layer_selection"]["searched"]["recipient"]
    assert sm["val_self_swap_best_layer"] == 2 and sm["val_self_swap_best"] == by_layer[2] == sm["val_self_swap_at_selected"]
    assert sm["scale_mode"] == "norm_ratio"
    assert sm["selected_layer_on_grid_edge"] is False and sm["layers_within_1se"] >= 1
    assert not [k for k in sm if "dark_memory" in k]
    assert sm["miss_recovery_n"] > 0 and sm["miss_recovery"] > 0.9
    assert sm["miss_recovery_shuffled_control"] < 0.3 and sm["miss_recovery_mean_key"] < 0.3
    assert summary["miss_recovery"]["n"] == sm["miss_recovery_n"]
    grid = json.loads((out / "layer_grid.json").read_text())
    assert {c["stage"] for c in grid} == {"coarse", "refine"}
    assert all(c["se"] == pytest.approx(L.binomial_se(c["val_transfer_accuracy"], c["n"])) for c in grid)
    assert not any("edge" in m for m in card["failure_modes"])


def test_the_seed_changes_the_split_and_seed_zero_keeps_the_published_one():
    facts = toy_facts()
    by_seed = {seed: L.load_or_build_factset(facts=facts, dataset_id="toy/facts", max_facts=None, seed=seed) for seed in (0, 1)}
    assert by_seed[0].dataset_hash == L.dataset_hash(L.subject_disjoint_split(facts))  # the default salt
    assert by_seed[0].dataset_hash != by_seed[1].dataset_hash
    assert {f.fact_id for f in by_seed[0].splits["test"]} != {f.fact_id for f in by_seed[1].splits["test"]}
    L.assert_subject_disjoint(by_seed[1].splits)
    again = L.load_or_build_factset(facts=facts, dataset_id="toy/facts", max_facts=None, seed=1)
    assert again.dataset_hash == by_seed[1].dataset_hash


def test_llm_eval_can_fit_on_all_training_facts_instead(toy, tmp_path):
    fs, donor, recip = toy
    summary = L.run_llm_eval("toy/donor", "toy/recipient", "base_to_base", tmp_path, donor_lm=donor, recipient_lm=recip,
                             factset=fs, n_boot=50, card_id="toy-all", fit_facts="all")
    card = load_card(tmp_path / "toy-all.card.json")
    assert card["evaluation"]["secondary_metrics"]["fit_facts"] == "all" and "fit_known_facts" in card["evaluation"]["baselines"]
    assert summary["n"]["train_calib"] == summary["n"]["train_all"]
    with pytest.raises(ValueError, match="fit_facts"):
        L.run_llm_eval("toy/donor", "toy/recipient", "base_to_base", tmp_path, donor_lm=donor, recipient_lm=recip,
                       factset=fs, fit_facts="some")


def test_llm_eval_flags_a_selection_on_the_edge_of_the_searched_range(toy, tmp_path):
    fs, donor, recip = toy
    L.run_llm_eval("toy/donor", "toy/recipient", "base_to_base", tmp_path, donor_lm=donor, recipient_lm=recip,
                   factset=fs, n_boot=50, card_id="toy-edge", layer_max_frac=0.43)  # searches layers 0..3 of 8
    card = load_card(tmp_path / "toy-edge.card.json")
    assert card["donor"]["layer"] == 3
    assert card["evaluation"]["secondary_metrics"]["selected_layer_on_grid_edge"] is True
    assert any("donor_upper" in m for m in card["failure_modes"])


def test_evaluate_only_reproduces_the_card_and_refuses_another_fact_set(toy_run, toy, tmp_path):
    out, _ = toy_run
    fs, donor, recip = toy
    key = load_key(out / "toy-key.card.json")
    res = L.evaluate_llm_key(key.card, key, tmp_path / "a", donor_lm=donor, recipient_lm=recip, factset=fs, n_boot=200)
    ev = key.card["evaluation"]
    assert res["score"] == pytest.approx(ev["score"]) and res["n_eval"] == ev["n_eval"]
    assert len(res["log_sha256"]) == 64 and (tmp_path / "a" / "results.jsonl").exists()

    other = L.load_or_build_factset(facts=toy_facts()[:-30], dataset_id="toy/facts", max_facts=None)
    with pytest.raises(L.ReproduceError, match="dataset_hash"):
        L.evaluate_llm_key(key.card, key, tmp_path / "b", donor_lm=donor, recipient_lm=recip, factset=other)

    foreign = json.loads(json.dumps(key.card))
    del foreign["evaluation"]["secondary_metrics"]["protocol.harness"]
    with pytest.raises(L.ReproduceError, match="harness"):
        L.evaluate_llm_key(foreign, key, tmp_path / "c", donor_lm=donor, recipient_lm=recip, factset=fs)


# --------------------------------------------------------------------------- reproduce command

@pytest.fixture
def toy_models(toy, monkeypatch):
    fs, donor, recip = toy
    loaded = []

    def from_pretrained(cls, model_id, device="auto", dtype="auto", revision=None, **kwargs):
        loaded.append({"model_id": model_id, "revision": revision, **kwargs})
        return {"toy/donor": donor, "toy/recipient": recip}[model_id]

    monkeypatch.setattr(L.LM, "from_pretrained", classmethod(from_pretrained))
    monkeypatch.setattr(L, "load_or_build_factset", lambda *a, **k: fs)
    monkeypatch.setattr(L, "ALLOWED_REPRODUCE_DATASETS", L.ALLOWED_REPRODUCE_DATASETS | {"toy/facts"})
    return loaded


def test_reproduce_refuses_unapproved_datasets(toy_run, tmp_path):
    out, _ = toy_run
    key = load_key(out / "toy-key.card.json")
    bad_llm = json.loads(json.dumps(key.card))
    bad_llm["evaluation"]["dataset_id"] = "evil/remote-script-dataset"
    with pytest.raises(L.ReproduceError, match="unapproved dataset"):
        L.evaluate_llm_key(bad_llm, key, tmp_path / "bad-llm")

    from platoskey.evals import embeddings_beir as E

    bad_emb = json.loads(json.dumps(key.card))
    bad_emb["track"] = "embeddings"
    bad_emb["direction"] = "query_to_old_index"
    bad_emb["evaluation"]["secondary_metrics"]["protocol.harness"] = E.HARNESS
    bad_emb["evaluation"]["secondary_metrics"]["protocol.dataset"] = "evil/remote-beir"
    with pytest.raises(L.ReproduceError, match="unapproved dataset"):
        E.evaluate_embeddings_key(bad_emb, key, tmp_path / "bad-emb")


def test_reproduce_command_scores_a_local_card_with_pinned_safe_loaders(toy_run, toy, toy_models, tmp_path):
    out, _ = toy_run
    _, donor, recip = toy
    r = CliRunner().invoke(main, ["reproduce", str(out / "toy-key.card.json"), "--out-dir", str(tmp_path / "rep")])
    assert r.exit_code == 0, r.output
    report = json.loads(r.output)
    card = load_card(out / "toy-key.card.json")
    assert report["within_interval"] is True and report["score"] == pytest.approx(card["evaluation"]["score"])
    assert report["card_ci_95"] == card["evaluation"]["ci_95"]
    assert json.loads((tmp_path / "rep" / "reproduction.json").read_text())["log_sha256"] == report["log_sha256"]
    assert [(m["model_id"], m["revision"]) for m in toy_models] == [("toy/donor", donor.revision), ("toy/recipient", recip.revision)]
    assert all(m["use_safetensors"] is True and m["trust_remote_code"] is False for m in toy_models)


def test_reproduce_command_refuses_unpinned_models_and_local_attestation(toy_run, toy_models, tmp_path):
    out, _ = toy_run
    for name in ("toy-key.card.json", "toy-key.safetensors"):
        (tmp_path / name).write_bytes((out / name).read_bytes())
    card = load_card(tmp_path / "toy-key.card.json")
    card["donor"]["revision"] = "main"
    (tmp_path / "toy-key.card.json").write_text(json.dumps(card))
    r = CliRunner().invoke(main, ["reproduce", str(tmp_path / "toy-key.card.json"), "--out-dir", str(tmp_path / "rep")])
    assert r.exit_code != 0 and "commit SHA" in r.output and not toy_models

    r = CliRunner().invoke(main, ["reproduce", str(out / "toy-key.card.json"), "--attest", "--out-dir", str(tmp_path / "rep2")])
    assert r.exit_code != 0 and "owner/name" in r.output and not toy_models


def test_reproduce_attest_submits_the_measured_score(toy_run, toy_models, tmp_path, monkeypatch):
    out, _ = toy_run
    sent = {}
    monkeypatch.setattr("platoskey.cli.pull_key", lambda slug, hub_url, cache_dir: load_key(out / "toy-key.card.json"))
    monkeypatch.setattr("platoskey.cli.submit_attestation", lambda **kw: sent.update(kw) or {"passed": True})
    r = CliRunner().invoke(main, ["reproduce", "tester/toy-key", "--attest", "--out-dir", str(tmp_path / "rep")])
    assert r.exit_code == 0, r.output
    report = json.loads(r.output)
    card = load_card(out / "toy-key.card.json")
    assert sent["slug"] == "tester/toy-key" and sent["score"] == report["score"] and sent["n_eval"] == report["n_eval"]
    assert sent["artifact_sha256"] == card["transform"]["artifact_sha256"]
    assert sent["env"]["log_sha256"] == report["log_sha256"] and sent["env"]["harness"].startswith("platoskey.llm_factual/")
    assert report["attestation"] == {"passed": True}


# --------------------------------------------------------------------------- toy embedding pair

class FakeEncoder:
    """Stand-in for ``E.Encoder``: a per-model rotation and shift of a bag-of-words code."""

    def __init__(self, model_id: str, dim: int, seed: int):
        self.model_id, self.dim = model_id, dim
        self.revision = hashlib.sha1(model_id.encode()).hexdigest()
        self.prompts = {"query": {"prompt_name": None, "prefix": "q: "}, "doc": {"prompt_name": None, "prefix": ""}}
        self.R = M.random_semi_orthogonal(K, dim, seed)
        self.shift = rng(seed).standard_normal(dim) * 0.2
        self.calls: list[tuple[str, tuple]] = []

    def encode(self, texts, role):
        self.calls.append((role, tuple(texts)))
        Z = np.stack([sum(_code(w, K) for w in t.split()) for t in texts])
        return M.l2_normalize(M.l2_normalize(Z) @ self.R + self.shift).astype(np.float32)


def toy_beir(query_seed: int):
    g = rng(11)
    docs = [" ".join(f"w{j}" for j in g.choice(600, 8, replace=False)) for _ in range(160)]
    q = rng(query_seed)
    picks = q.choice(len(docs), 40, replace=False)
    queries = [" ".join(q.choice(docs[i].split(), 4, replace=False)) for i in picks]
    qrels = {f"q{n}": {f"d{i}": 1} for n, i in enumerate(picks)}
    return E.BeirData("toy", "toy/beir", [f"d{i}" for i in range(len(docs))], docs,
                      [f"q{n}" for n in range(len(queries))], queries, qrels)


@pytest.fixture(scope="module")
def encoders():
    return FakeEncoder("fake/old", 40, seed=5), FakeEncoder("fake/new", 48, seed=6)


def _emb_run(tmp, encoders, data, **kw):
    old, new = encoders
    summary = E.run_embeddings_eval("fake/old", "fake/new", "query_to_old_index", tmp, old_encoder=old, new_encoder=new,
                                    data=data, n_boot=100, card_id="toy-emb", author="tests", **kw)
    return summary, load_card(tmp / "toy-emb.card.json")


def test_index_sample_calibration_uses_index_documents_and_never_the_queries(encoders, tmp_path):
    a, b = toy_beir(1), toy_beir(2)
    assert a.corpus_texts == b.corpus_texts and a.query_texts != b.query_texts
    sa, ca = _emb_run(tmp_path / "a", encoders, a, calib_source="index_sample", n_calib=100, calib_sweep=(20, 50))
    _, cb = _emb_run(tmp_path / "b", encoders, b, calib_source="index_sample", n_calib=100)
    assert validate_card(ca) == []
    assert ca["regime"] == "in_domain_index_sample" and ca["calibration"]["dataset_id"] == "toy/beir:corpus-sample"
    assert ca["calibration"]["n_samples"] == 90  # 100 sampled, 10 held out
    sm = ca["evaluation"]["secondary_metrics"]
    assert sm["calib_role"] == "doc" and sm["calib_fraction_of_index"] == pytest.approx(100 / 160)
    # Different queries and relevance labels, same index: the fitted key must be byte-identical.
    assert ca["transform"]["artifact_sha256"] == cb["transform"]["artifact_sha256"]
    assert ca["evaluation"]["score"] > 0.8 * ca["evaluation"]["baselines"]["old_native"] > 0.4
    curve = json.loads((tmp_path / "a" / "learning_curve.json").read_text())
    assert [p["n"] for p in curve["points"]] == [20, 50, 90]
    assert all({"scaled_procrustes", "scaled_procrustes_no_mu_tgt"} <= set(p["ndcg_at_10"]) for p in curve["points"])
    assert sa["learning_curve"] == curve["points"]


def test_published_variant_is_fixed_by_direction_and_never_by_the_test_queries(encoders, tmp_path):
    g = rng(3)
    calib = [" ".join(f"w{j}" for j in g.choice(600, 6, replace=False)) for _ in range(300)]
    old, new = encoders
    sa, ca = _emb_run(tmp_path / "a", encoders, toy_beir(1), calib_texts=list(calib))
    _, cb = _emb_run(tmp_path / "b", encoders, toy_beir(2), calib_texts=list(calib))
    assert ca["regime"] == "out_of_domain"
    # Query-side mapping publishes the map without the target mean; the one with it is a baseline.
    assert sa["variant"]["selected"] == ca["evaluation"]["secondary_metrics"]["selected_variant"] == "scaled_procrustes_no_mu_tgt"
    assert sa["variant"]["rule"] == ca["evaluation"]["secondary_metrics"]["variant_rule"] == "by_direction"
    assert "add_mu_tgt" not in ca["transform"]["apply_order"] and "mu_tgt" not in ca["transform"]["tensor_names"]
    assert "scaled_procrustes" in ca["evaluation"]["baselines"] and "scaled_procrustes_no_mu_tgt" not in ca["evaluation"]["baselines"]
    assert ca["evaluation"]["score"] == pytest.approx(sa["metrics"]["scaled_procrustes_no_mu_tgt"]["ndcg_at_10"])
    assert ca["transform"]["artifact_sha256"] == cb["transform"]["artifact_sha256"]

    # Document translation publishes the map with the target mean; either choice can be forced.
    doc = E.run_embeddings_eval("fake/old", "fake/new", "doc_to_new_index", tmp_path / "doc", old_encoder=old, new_encoder=new,
                                data=toy_beir(1), n_boot=50, calib_texts=list(calib), card_id="toy-doc")
    assert doc["variant"]["selected"] == "scaled_procrustes"
    assert "add_mu_tgt" in load_card(tmp_path / "doc" / "toy-doc.card.json")["transform"]["apply_order"]
    forced = E.run_embeddings_eval("fake/old", "fake/new", "query_to_old_index", tmp_path / "forced", old_encoder=old,
                                   new_encoder=new, data=toy_beir(1), n_boot=50, calib_texts=list(calib), card_id="toy-forced",
                                   mean_variant="with")
    assert forced["variant"] == {**forced["variant"], "selected": "scaled_procrustes", "rule": "forced"}


def test_embeddings_evaluate_only_reproduces_the_card_and_checks_the_dataset(encoders, tmp_path):
    data = toy_beir(1)
    _emb_run(tmp_path / "run", encoders, data, calib_source="index_sample", n_calib=100)
    key = load_key(tmp_path / "run" / "toy-emb.card.json")
    old, new = encoders
    res = E.evaluate_embeddings_key(key.card, key, tmp_path / "rep", old_encoder=old, new_encoder=new, data=data, n_boot=100)
    assert res["score"] == pytest.approx(key.card["evaluation"]["score"]) and res["n_eval"] == 40
    assert len(res["log_sha256"]) == 64
    with pytest.raises(E.ReproduceError, match="dataset_hash"):
        E.evaluate_embeddings_key(key.card, key, tmp_path / "rep2", old_encoder=old, new_encoder=new, data=toy_beir(2))


# --------------------------------------------------------------------------- registry and findings scripts

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def _script(name: str):
    path = SCRIPTS / f"{name}.py"
    if not path.is_file():
        pytest.skip("scripts/ not present")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_published_evidence_regenerates_the_findings(toy, encoders, tmp_path):
    fs, donor, recip = toy
    old, new = encoders
    runs, registry = tmp_path / "runs", tmp_path / "registry"
    for slug, regime in (("toy-base", "base_to_base"), ("toy-it", "instruct_to_instruct_raw")):
        L.run_llm_eval("toy/donor", "toy/recipient", regime, runs / slug, donor_lm=donor, recipient_lm=recip,
                       factset=fs, n_boot=100, card_id=slug)
    g = rng(3)
    calib = [" ".join(f"w{j}" for j in g.choice(600, 6, replace=False)) for _ in range(300)]
    E.run_embeddings_eval("fake/old", "fake/new", "query_to_old_index", runs / "toy-emb", old_encoder=old, new_encoder=new,
                          data=toy_beir(1), n_boot=100, calib_texts=calib, calib_sweep=(50,), card_id="toy-emb")
    E.run_embeddings_eval("fake/old", "fake/new", "query_to_old_index", runs / "toy-emb-index", old_encoder=old,
                          new_encoder=new, data=toy_beir(1), n_boot=100, calib_source="index_sample", n_calib=100,
                          card_id="toy-emb-index")
    # A second seed of one run: published as a replicate of its card, not as a card of its own.
    other_split = L.load_or_build_factset(facts=toy_facts(), dataset_id="toy/facts", max_facts=None, seed=1)
    L.run_llm_eval("toy/donor", "toy/recipient", "base_to_base", runs / "toy-base--s1", donor_lm=donor, recipient_lm=recip,
                   factset=other_split, n_boot=100, seed=1, card_id="toy-base--s1")
    (runs / "_scratch").mkdir()
    publish, analyze = _script("publish_registry"), _script("analyze_runs")

    assert publish.publish(runs, registry) == ["toy-base", "toy-emb", "toy-emb-index", "toy-it"]
    assert not (registry / "cards" / "toy-base--s1.card.json").exists()
    assert {p.name for p in (registry / "evidence" / "toy-base" / "replicates" / "seed1").iterdir()} == {"summary.json", "results.jsonl.gz"}
    log = registry / "evidence" / "toy-base" / "results.jsonl.gz"
    first = log.read_bytes()
    publish.publish(runs, registry)
    assert log.read_bytes() == first  # no timestamp in the gzip header
    assert load_key(registry / "cards" / "toy-emb.card.json").verified
    assert {p.name for p in (registry / "evidence" / "toy-emb").iterdir()} == {"per_query.jsonl.gz", "learning_curve.json", "summary.json"}

    text = analyze.render(registry)
    assert text == analyze.render(registry)
    card = load_card(registry / "cards" / "toy-base.card.json")
    assert f"| `toy-base` | donor → recipient | base → base | 3 → 2 | {100 * card['evaluation']['score']:.1f}% (" in text
    # The same toy models under two regimes agree on every common fact.
    assert "| donor → recipient | `toy-base` | `toy-it` |" in text and "| 0 | 0 | 1.000 |" in text
    assert "| new → old | query to old index | toy/beir |" in text and "own index sample, 90 texts" in text
    seeds = next(line for line in text.splitlines() if line.startswith("| `toy-base` | 2 |"))
    replicate = json.loads((registry / "evidence" / "toy-base" / "replicates" / "seed1" / "summary.json").read_text())
    assert f"{100 * replicate['accuracy']['transfer']:.1f}%" in seeds
    analyze.main(["--registry", str(registry), "--out", str(tmp_path / "FINDINGS.md")])
    assert (tmp_path / "FINDINGS.md").read_text(encoding="utf-8") == text

    leaky = json.loads((runs / "toy-it" / "toy-it.card.json").read_text())
    leaky["notes"] = "weights at /Users/someone/keys"
    (runs / "toy-it" / "toy-it.card.json").write_text(json.dumps(leaky))
    with pytest.raises(SystemExit, match="local path"):
        publish.publish(runs, registry)
