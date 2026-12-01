import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from platoskey import math_ops as M
from platoskey.cards import build_card, endpoint
from platoskey.cli import main
from platoskey.evals import llm_factual as L
from platoskey.io import KeyLoadError, KeyVerificationError, load_key, save_key, sha256_file
from platoskey.schema import validate_card

SPEC = Path(__file__).resolve().parents[3] / "spec" / "key-card-v0.schema.json"


def rng(seed=0):
    return np.random.default_rng(seed)


def isotropic(n, d, seed=0, shift=1.0):
    """Rows with exactly isotropic centred covariance (Xc^T Xc = n I)."""
    A = rng(seed).standard_normal((n, d))
    Q, _ = np.linalg.qr(A - A.mean(0))
    return Q * np.sqrt(n) + shift


def make_card(key, card_id="test-key", d_in=None, d_out=None):
    d_in = d_in or key.d_in
    d_out = d_out or key.d_out
    return build_card(
        card_id=card_id, track="embeddings", status="verified_original", title="test",
        direction="query_to_old_index", donor=endpoint("org/donor", d_in, "embedding"),
        recipient=endpoint("org/recipient", d_out, "embedding"), key=key,
        evaluation={"dataset_id": "synthetic", "primary_metric": "cos", "score": 1.0, "baselines": {"x": 0.0}},
        author="tests",
    )


# --------------------------------------------------------------------------- schema

def test_bundled_schema_matches_spec():
    from importlib import resources

    bundled = json.loads(resources.files("platoskey").joinpath("schemas/key-card-v0.schema.json").read_text())
    if not SPEC.exists():
        pytest.skip("spec/ not present")
    assert bundled == json.loads(SPEC.read_text())


def test_schema_validator_rejects_bad_cards():
    key = M.fit_orthogonal_procrustes(rng().standard_normal((50, 4)), rng(1).standard_normal((50, 4)))
    card = make_card(key)
    assert validate_card(card) == []
    bad = json.loads(json.dumps(card))
    bad["status"] = "great"
    bad["transform"]["apply_order"].append("teleport")
    del bad["attribution"]["date"]
    bad["donor"]["dim"] = "4"
    errs = validate_card(bad)
    assert len(errs) == 4, errs


# --------------------------------------------------------------------------- solvers

@pytest.mark.parametrize("dx,dy", [(16, 16), (12, 20), (20, 12)])
def test_semi_orthogonality(dx, dy):
    X, Y = rng(0).standard_normal((300, dx)), rng(1).standard_normal((300, dy))
    W = M.fit_orthogonal_procrustes(X, Y).tensors["W"]
    assert W.shape == (dx, dy)
    if dx >= dy:
        np.testing.assert_allclose(W.T @ W, np.eye(dy), atol=1e-10)
    if dx <= dy:
        np.testing.assert_allclose(W @ W.T, np.eye(dx), atol=1e-10)
    R = M.random_semi_orthogonal(dx, dy, seed=3)
    if dx >= dy:
        np.testing.assert_allclose(R.T @ R, np.eye(dy), atol=1e-10)
    else:
        np.testing.assert_allclose(R @ R.T, np.eye(dx), atol=1e-10)


def test_identity_pair_gives_identity():
    X = rng().standard_normal((200, 10)) + 2.0
    key = M.fit_orthogonal_procrustes(X, X)
    np.testing.assert_allclose(key.tensors["W"], np.eye(10), atol=1e-10)
    assert key.tensors["scale"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(key.apply(X), X, atol=1e-10)


@pytest.mark.parametrize("dx,dy", [(24, 24), (16, 32), (32, 16)])
def test_exact_recovery_rotation_scale_shift(dx, dy):
    X = isotropic(400, dx, seed=2) if dx > dy else rng(2).standard_normal((400, dx)) * 3 + 0.5
    Q = M.random_semi_orthogonal(dx, dy, seed=7)
    shift = rng(9).standard_normal(dy) * 4
    Y = 2.5 * X @ Q + shift
    key = M.fit_orthogonal_procrustes(X, Y)
    assert key.apply_order == ["center_src", "matmul_W", "scale", "add_mu_tgt"]
    assert key.tensors["scale"][0] == pytest.approx(2.5, rel=1e-9)
    np.testing.assert_allclose(key.tensors["W"], Q, atol=1e-8)
    np.testing.assert_allclose(key.apply(X), Y, atol=1e-8)
    Xn = rng(5).standard_normal((7, dx))
    np.testing.assert_allclose(key.apply(Xn), 2.5 * Xn @ Q + shift, atol=1e-8)


def test_rank_truncation_and_method_names():
    X, Y = rng(0).standard_normal((100, 8)), rng(1).standard_normal((100, 6))
    k = M.fit_orthogonal_procrustes(X, Y, rank=3)
    assert k.method == "low_rank_svd" and np.linalg.matrix_rank(k.tensors["W"]) == 3
    assert M.fit_orthogonal_procrustes(X, Y, scale=False).method == "semi_orthogonal"
    assert M.fit_orthogonal_procrustes(X[:, :6], Y, scale=False).method == "orthogonal_procrustes"
    with pytest.raises(ValueError):
        M.fit_orthogonal_procrustes(X, Y, rank=7)


def test_ridge_closed_form_and_dual():
    X = rng(0).standard_normal((300, 10))
    B = rng(1).standard_normal((10, 5))
    Y = X @ B + 1.0
    k = M.fit_ridge(X, Y, alpha=1e-9)
    np.testing.assert_allclose(k.apply(X), Y, atol=1e-6)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    np.testing.assert_allclose(M.fit_ridge(X, Y, alpha=3.0).tensors["W"],
                               np.linalg.solve(Xc.T @ Xc + 3 * np.eye(10), Xc.T @ Yc), atol=1e-10)
    Xw, Yw = rng(2).standard_normal((20, 50)), rng(3).standard_normal((20, 4))  # n < d: dual form
    Xwc, Ywc = Xw - Xw.mean(0), Yw - Yw.mean(0)
    np.testing.assert_allclose(M.fit_ridge(Xw, Yw, alpha=0.5).tensors["W"],
                               np.linalg.solve(Xwc.T @ Xwc + 0.5 * np.eye(50), Xwc.T @ Ywc), atol=1e-8)


def test_random_orthogonal_control_with_affine():
    X, Y = rng(0).standard_normal((100, 6)), rng(1).standard_normal((100, 4))
    k = M.fit_random_orthogonal(6, 4, seed=1, X=X, Y=Y)
    assert k.apply_order == ["center_src", "matmul_W", "scale", "add_mu_tgt"]
    np.testing.assert_allclose(k.tensors["mu_tgt"], Y.mean(0))


def test_apply_all_ops_and_orientations():
    W = rng(0).standard_normal((5, 3))
    t = {"W": W, "mu_src": np.ones(5), "scale": np.array([2.0]), "bias": np.arange(3.0), "mu_tgt": np.full(3, 0.5)}
    x = rng(1).standard_normal(5)
    order = ["l2_normalize_src", "center_src", "matmul_W", "scale", "add_bias", "add_mu_tgt", "l2_normalize_out"]
    xn = x / np.linalg.norm(x)
    z = ((xn - 1) @ W) * 2 + np.arange(3.0) + 0.5
    np.testing.assert_allclose(M.apply_transform(x, t, order), z / np.linalg.norm(z))
    tc = dict(t, W=W.T)
    np.testing.assert_allclose(M.apply_transform(x, tc, order, "col_vector_Wx"), z / np.linalg.norm(z))
    with pytest.raises(KeyError):
        M.apply_transform(x, {"W": W}, ["center_src", "matmul_W"])
    with pytest.raises(ValueError):
        M.apply_transform(x, t, ["bogus"])


# --------------------------------------------------------------------------- fixtures

def _fixture_key():
    X = rng(0).standard_normal((200, 6)) * 2 + 3
    Y = rng(1).standard_normal((200, 6)) - 4
    return M.fit_orthogonal_procrustes(X, Y, normalize_in=True)


def test_fixture_roundtrip_and_portable_generator():
    k = _fixture_key()
    fx = M.make_fixture(6, k.tensors, k.apply_order)
    assert len(fx["input_head"]) == 6 and len(fx["expected_output_head"]) == 6
    assert M.verify_fixture(k.tensors, k.apply_order, fx)
    a, b = M.fixture_input(16, 1337), M.fixture_input(16, 1337)
    assert np.array_equal(a, b) and np.all(a >= -1) and np.all(a < 1)
    assert not np.array_equal(a, M.fixture_input(16, 1338))
    # splitmix64 first output for seed 0 is 0xE220A8397B1DCDAF (reference value)
    assert M.fixture_input(1, 0)[0] == pytest.approx((0xE220A8397B1DCDAF >> 11) * 2.0**-53 * 2 - 1)


def test_fixture_catches_transposed_W():
    k = _fixture_key()
    fx = M.make_fixture(6, k.tensors, k.apply_order)
    bad = dict(k.tensors, W=k.tensors["W"].T)
    assert not M.verify_fixture(bad, k.apply_order, fx)
    # non-square transposed W -> shape error is reported as a failed check, not an exception
    k2 = M.fit_orthogonal_procrustes(rng(0).standard_normal((50, 6)), rng(1).standard_normal((50, 4)))
    fx2 = M.make_fixture(6, k2.tensors, k2.apply_order)
    chk = M.verify_fixture(dict(k2.tensors, W=k2.tensors["W"].T), k2.apply_order, fx2)
    assert not chk and "apply failed" in chk.message


def test_fixture_catches_missing_means():
    k = _fixture_key()
    fx = M.make_fixture(6, k.tensors, k.apply_order)
    no_src = [o for o in k.apply_order if o != "center_src"]
    no_tgt = [o for o in k.apply_order if o != "add_mu_tgt"]
    assert not M.verify_fixture(k.tensors, no_src, fx)
    assert not M.verify_fixture(k.tensors, no_tgt, fx)
    t = dict(k.tensors)
    t.pop("mu_src")
    chk = M.verify_fixture(t, k.apply_order, fx)
    assert not chk and "mu_src" in chk.message


def test_fixture_catches_swapped_normalization_order():
    k = _fixture_key()
    assert k.apply_order[:2] == ["l2_normalize_src", "center_src"]
    fx = M.make_fixture(6, k.tensors, k.apply_order)
    swapped = ["center_src", "l2_normalize_src"] + k.apply_order[2:]
    assert not M.verify_fixture(k.tensors, swapped, fx)
    k2 = M.fit_orthogonal_procrustes(rng(0).standard_normal((100, 6)), rng(1).standard_normal((100, 6)) + 5, normalize_out=True)
    fx2 = M.make_fixture(6, k2.tensors, k2.apply_order)
    moved = ["center_src", "matmul_W", "scale", "l2_normalize_out", "add_mu_tgt"]
    assert not M.verify_fixture(k2.tensors, moved, fx2)


# --------------------------------------------------------------------------- io / loader

def test_save_and_load_native_card(tmp_path):
    X, Y = rng(0).standard_normal((100, 8)), rng(1).standard_normal((100, 5))
    key = M.fit_orthogonal_procrustes(X, Y)
    st, cj = tmp_path / "k.safetensors", tmp_path / "k.card.json"
    card = save_key(st, cj, key.tensors, make_card(key))
    assert card["transform"]["artifact_sha256"] == sha256_file(st)
    assert validate_card(json.loads(cj.read_text())) == []
    from safetensors import safe_open

    with safe_open(str(st), "numpy") as f:
        assert f.metadata() == {"platoskey_card_id": "test-key", "schema_version": "0.1.0"}
        assert f.get_tensor("W").dtype == np.float32
    for p in (cj, st):  # loading via weights path finds the sibling card
        lk = load_key(p)
        assert lk.source_format == "key_card" and lk.verified
        np.testing.assert_allclose(lk.apply(X), key.apply(X), atol=1e-4)
    assert not list(tmp_path.glob("*.tmp"))


def test_load_detects_tampered_weights_and_card(tmp_path):
    key = M.fit_orthogonal_procrustes(rng(0).standard_normal((100, 4)), rng(1).standard_normal((100, 4)))
    st, cj = tmp_path / "k.safetensors", tmp_path / "k.card.json"
    save_key(st, cj, key.tensors, make_card(key))
    card = json.loads(cj.read_text())
    card["transform"]["apply_order"] = [o for o in card["transform"]["apply_order"] if o != "add_mu_tgt"]
    cj.write_text(json.dumps(card))
    with pytest.raises(KeyVerificationError, match="fixture"):
        load_key(cj)
    save_key(st, cj, key.tensors, make_card(key))
    from safetensors.numpy import save_file

    save_file({k: v.astype(np.float32) * 1.01 for k, v in key.tensors.items()}, str(st))
    with pytest.raises(KeyVerificationError, match="SHA256"):
        load_key(cj)


def test_load_plato_maps_style(tmp_path):
    from safetensors.numpy import save_file

    d = 6
    R = M.random_semi_orthogonal(d, d, 3)  # plato-maps: z_B = mu_b + s * R @ (z_A - mu_a), R is (d_out, d_in)
    mu_a, mu_b, s = rng(1).standard_normal(d), rng(2).standard_normal(d), 1.7
    p = tmp_path / "map.safetensors"
    save_file({"R": R.astype(np.float32), "mu_a": mu_a.astype(np.float32), "mu_b": mu_b.astype(np.float32),
               "scale": np.array([s])}, str(p), metadata={"format": "plato-maps"})
    lk = load_key(p)
    assert lk.source_format == "plato_maps" and lk.matrix_orientation == "col_vector_Wx"
    z = rng(4).standard_normal(d)
    np.testing.assert_allclose(lk.apply(z), mu_b + s * R.astype(np.float32) @ (z - mu_a.astype(np.float32)), atol=1e-5)
    assert lk.fixture_check is None and not lk.verified


def test_load_nynxz_style_does_not_double_scale(tmp_path):
    from safetensors.numpy import save_file

    d_in, d_out = 8, 5
    weight = np.ascontiguousarray((2.0 * M.random_semi_orthogonal(d_in, d_out, 1)).T)  # (d_out, d_in), scale baked in
    mu_x, mu_y = rng(1).standard_normal(d_in), rng(2).standard_normal(d_out)
    p = tmp_path / "qwen_to_x_ridge.safetensors"
    save_file({"weight": weight.astype(np.float16), "mu_x": mu_x.astype(np.float32), "mu_y": mu_y.astype(np.float32),
               "scale": np.array([2.0], np.float32), "source_token_rms": np.array([1.0], np.float32)},
              str(p), metadata={"plato.method": "ridge", "plato.format_version": "1"})
    lk = load_key(p)
    assert lk.source_format == "nynxz_platokeys" and "scale" not in lk.apply_order
    x = rng(3).standard_normal(d_in)
    np.testing.assert_allclose(lk.apply(x), mu_y + (x - mu_x) @ weight.astype(np.float16).astype(np.float64).T, atol=1e-3)


def test_load_generic_safetensors_aliases(tmp_path):
    from safetensors.numpy import save_file

    W = rng(0).standard_normal((7, 3))
    p = tmp_path / "custom.safetensors"
    save_file({"rotation": W.astype(np.float32), "mean_x": np.zeros(7, np.float32), "mean_y": np.ones(3, np.float32)}, str(p))
    lk = load_key(p)
    assert lk.matrix_orientation == "row_vector_xW"
    assert lk.apply_order == ["center_src", "matmul_W", "add_mu_tgt"]


def test_load_hanxiao_npz(tmp_path):
    d_in, d_out = 6, 4
    R = M.random_semi_orthogonal(d_in, d_out, 2)  # hanxiao: (d_in, d_out), x @ R
    mu_x, mu_y = rng(1).standard_normal(d_in) * 0.1, rng(2).standard_normal(d_out) * 0.1
    p = tmp_path / "adapter.npz"
    np.savez(p, R=R, s=np.array([1.3]), mu_x=mu_x, mu_y=mu_y, kind=np.array(["affine"]))
    lk = load_key(p)
    assert lk.source_format == "hanxiao_npz"
    assert lk.apply_order[0] == "l2_normalize_src" and lk.apply_order[-1] == "l2_normalize_out"
    x = rng(3).standard_normal(d_in)
    xn = x / np.linalg.norm(x)
    z = mu_y + 1.3 * (xn - mu_x) @ R
    np.testing.assert_allclose(lk.apply(x), z / np.linalg.norm(z), atol=1e-10)


def test_npz_refuses_pickle(tmp_path):
    p = tmp_path / "evil.npz"
    np.savez(p, R=np.eye(3), meta=np.array([{"a": 1}], dtype=object))
    with pytest.raises(KeyLoadError, match="pickle"):
        load_key(p)


# --------------------------------------------------------------------------- fact set

def F(i, subj, tgt, rel="P1", tpl="{} speaks"):
    return L.Fact(f"f{i}", subj, rel, tpl, tpl.format(subj), tgt, "test")


def test_leak_filter():
    facts = [
        F(0, "Apple A5", "Apple", tpl="{} was created by"),
        F(1, "Toyota Corolla", "Toyota", tpl="{} is produced by"),
        F(2, "Danielle Darrieux", "French"),
        F(3, "The French Connection", "French"),
        F(4, "Paris Hilton", "English", tpl="{} is an English-speaking"),  # answer in prompt
        F(5, "Microsoft Windows XP", "Microsoft Corporation", tpl="{} is developed by"),  # token leak
        F(6, "Berlin", "Germany", tpl="{} is the capital of"),
    ]
    kept, dropped = L.leak_filter(facts)
    assert [f.fact_id for f in kept] == ["f2", "f6"]
    reasons = {f.fact_id: r for f, r in dropped}
    assert reasons["f0"] == "answer_in_subject" and reasons["f4"] == "answer_in_prompt"
    assert reasons["f5"] == "answer_token_in_subject"
    # Partial-word overlap is not a leak ("Paris" vs "Parisian")
    assert L.leak_reason(F(7, "Parisian Nights", "Paris")) is None


def test_subject_disjoint_split_and_hash():
    facts = [F(i, f"Subject {i % 150}", f"T{i % 7}", rel=f"P{i % 3}") for i in range(600)]
    facts += [F(1000 + i, f"  subject {i}  ", "X") for i in range(20)]  # case/space variants of same subjects
    sp = L.subject_disjoint_split(facts)
    assert sum(len(v) for v in sp.values()) == len(facts)
    assert all(len(v) > 0 for v in sp.values())
    subj = {k: {L.canonical_subject(f.subject) for f in v} for k, v in sp.items()}
    assert not (subj["train"] & subj["val"]) and not (subj["train"] & subj["test"]) and not (subj["val"] & subj["test"])
    assert L.dataset_hash(sp) == L.dataset_hash(L.subject_disjoint_split(facts))
    with pytest.raises(AssertionError):
        L.assert_subject_disjoint({"train": [facts[0]], "test": [facts[0]]})


def test_factset_curated_offline():
    fs = L.load_or_build_factset("curated", max_facts=None)
    assert fs.n_leak_dropped >= 3  # Mexico City, Kuwait City, Singapore, Luxembourg
    assert all(L.leak_reason(f) is None for v in fs.splits.values() for f in v)
    assert len(fs.dataset_hash) == 64


def test_answer_matching():
    assert L.answer_matches(" French and English", "French")
    assert L.answer_matches("\n  new  york city", "New York")
    assert not L.answer_matches(" Frenchman", "French")
    assert not L.answer_matches(" English", "French")


def test_outlier_filter_drops_massive_activations():
    A = rng(0).standard_normal((500, 64)) + 0.1
    A[[3, 77, 123, 400]] *= 100.0  # attention-sink style massive activations
    mask, stats = M.robust_outlier_mask(np.linalg.norm(A, axis=1))
    assert set(np.where(mask)[0]) == {3, 77, 123, 400}
    assert stats["n_flagged"] == 4
    m2, _ = L.outlier_exclusions([{5: A}, {2: rng(1).standard_normal((500, 32))}])
    assert set(np.where(m2)[0]) == {3, 77, 123, 400}
    m3, st3 = M.robust_outlier_mask(np.linalg.norm(A, axis=1), k_mad=5.0)  # opt-in MAD rule is a superset
    assert set(np.where(mask)[0]) <= set(np.where(m3)[0])


def test_make_pairs_same_relation_distinct_answer():
    facts = [F(0, "A", "x", "P1"), F(1, "B", "y", "P1"), F(2, "C", "x", "P1"), F(3, "D", "z", "P2")]
    pairs = L.make_pairs([0, 1, 3], [0, 1, 2, 3], facts)
    for a, b in pairs:
        assert facts[a].relation_id == facts[b].relation_id and facts[a].target != facts[b].target
    assert 3 not in [a for a, _ in pairs]  # no partner in P2


# --------------------------------------------------------------------------- statistics

def test_clustered_bootstrap_ci_sanity():
    y = np.r_[np.ones(500), np.zeros(500)]
    lo, hi = M.clustered_bootstrap_ci(y, np.arange(1000), n_boot=2000, seed=0)
    assert lo < 0.5 < hi and hi - lo < 0.08
    # perfectly correlated clusters -> much wider CI than iid
    clusters = np.repeat(np.arange(10), 100)
    yc = np.repeat(rng(0).integers(0, 2, 10), 100).astype(float)
    lo_c, hi_c = M.clustered_bootstrap_ci(yc, clusters, n_boot=2000, seed=0)
    assert (hi_c - lo_c) > 3 * (hi - lo)
    assert M.clustered_bootstrap_ci([1, 1, 1], ["a", "a", "a"]) == (1.0, 1.0)
    assert M.clustered_bootstrap_ci([1, 0, 1, 1], [0, 1, 2, 3], seed=5) == M.clustered_bootstrap_ci([1, 0, 1, 1], [0, 1, 2, 3], seed=5)
    d, lo_p, hi_p = M.paired_bootstrap_ci(np.ones(100) * 0.6, np.ones(100) * 0.5)
    assert d == pytest.approx(0.1) and lo_p == pytest.approx(0.1) and hi_p == pytest.approx(0.1)


# --------------------------------------------------------------------------- embeddings helpers

def test_retrieval_metrics_trec_conventions():
    from platoskey.evals.embeddings_beir import BeirData, per_query_metrics, resolve_prompts, retrieve_topk

    D = np.eye(4)
    Q = np.array([[0.9, 0.1, 0, 0], [0, 0, 0.2, 1.0]])
    data = BeirData("t", "t", ["d0", "d1", "d2", "d3"], ["a", "b", "c", "d"], ["q0", "q1"], ["x", "y"],
                    {"q0": {"d0": 1}, "q1": {"d2": 2, "d3": 1}})
    top = retrieve_topk(Q, D, k=4)
    assert top[0, 0] == 0 and list(top[1, :2]) == [3, 2]
    m = per_query_metrics(top, data)
    assert m["ndcg_at_10"][0] == pytest.approx(1.0)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert m["ndcg_at_10"][1] == pytest.approx((1 / np.log2(2) + 2 / np.log2(3)) / idcg)
    assert np.all(m["recall_at_100"] == 1.0)
    assert resolve_prompts("intfloat/e5-base-v2")["query"]["prefix"] == "query: "
    assert resolve_prompts("nomic-ai/nomic-embed-text-v1.5")["doc"]["prefix"] == "search_document: "
    bge = resolve_prompts("BAAI/bge-small-en-v1.5", {"query": "", "document": ""})  # ST>=6 empty defaults
    assert bge["query"]["prefix"].startswith("Represent this sentence") and bge["doc"]["prefix"] == ""
    qwen = resolve_prompts("Qwen/Qwen3-Embedding-0.6B", {"query": "Instruct: x\nQuery:", "document": ""})
    assert qwen["query"]["prompt_name"] == "query" and qwen["doc"]["prompt_name"] is None


# --------------------------------------------------------------------------- tiny LM: hook correctness (offline)

@pytest.fixture(scope="module")
def tiny_lm():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<pad>", "<unk>", "the", "capital", "of", "is", "france", "paris", "japan", "tokyo", "new", "south", "wales",
             "sydney", "city", "speaks", "danielle", "darrieux", "french"]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.normalizer = __import__("tokenizers").normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    model = transformers.LlamaForCausalLM(cfg).float()
    return L.LM(model, tok, "tiny", "cpu")


def test_subject_last_token_and_capture_matches_hidden_states(tiny_lm):
    torch = pytest.importorskip("torch")
    f = L.Fact("x", "New South Wales", "P36", "The capital of {} is", "The capital of New South Wales is", "Sydney", "t")
    ids, pos = tiny_lm.encode(f, "raw")
    toks = tiny_lm.tok.convert_ids_to_tokens(ids)
    assert toks[pos] == "wales" and toks[pos - 2] == "new"
    enc = L.Encoded([ids, tiny_lm.encode(L.Fact("y", "France", "P36", "The capital of {} is",
                                                  "The capital of France is", "Paris", "t"), "raw")[0]],
                    [pos, 3])
    acts = L.extract(tiny_lm, enc, [1, 2])
    with torch.no_grad():  # left-padded batch must match the unpadded single-sequence reference
        hs = tiny_lm.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    np.testing.assert_allclose(acts[2][0], hs[3][0, pos].numpy(), atol=1e-4)


def test_patch_hook_self_patch_is_noop_and_foreign_patch_changes_output(tiny_lm):
    torch = pytest.importorskip("torch")
    fa = L.Fact("a", "France", "P36", "The capital of {} is", "The capital of France is", "Paris", "t")
    fb = L.Fact("b", "Japan", "P36", "The capital of {} is", "The capital of Japan is", "Tokyo", "t")
    enc = L.encode_facts(tiny_lm, [fa, fb], "raw")
    acts = L.extract(tiny_lm, enc, [1])
    base_cap, base_txt = tiny_lm.run(enc.ids, enc.pos, capture_layers=[3], max_new_tokens=3)
    self_cap, self_txt = tiny_lm.run(enc.ids, enc.pos, capture_layers=[3], patch_layer=1, patch_vecs=acts[1], max_new_tokens=3)
    np.testing.assert_allclose(self_cap[3], base_cap[3], atol=1e-5)
    assert self_txt == base_txt
    swap_cap, _ = tiny_lm.run(enc.ids, enc.pos, capture_layers=[3], patch_layer=1, patch_vecs=acts[1][::-1].copy(), max_new_tokens=1)
    assert np.abs(swap_cap[3] - base_cap[3]).max() > 1e-3
    # swapping A's state into B's prompt makes B's downstream state equal A's (same position, same prefix)
    np.testing.assert_allclose(swap_cap[3][1], base_cap[3][0], atol=1e-4)


# --------------------------------------------------------------------------- CLI end-to-end

def test_cli_fit_transform_verify_build_index(tmp_path):
    runner = CliRunner()
    X = (rng(0).standard_normal((200, 8)) + 1).astype(np.float32)
    Q = M.random_semi_orthogonal(8, 12, 1)  # d_x < d_y: exactly recoverable
    Y = (1.5 * X @ Q + 2).astype(np.float32)
    np.save(tmp_path / "x.npy", X)
    np.save(tmp_path / "y.npy", Y)
    cards = tmp_path / "cards"
    r = runner.invoke(main, ["fit", "--src", str(tmp_path / "x.npy"), "--tgt", str(tmp_path / "y.npy"),
                             "--out", str(cards / "alpha" / "demo-key"), "--id", "demo-key",
                             "--donor-model", "org/a", "--recipient-model", "org/b"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["score"] > 0.999 and out["baselines"]["shuffled_control"] < 0.2
    assert abs(out["baselines"]["mean_key"]) < 0.1
    card_path = cards / "alpha" / "demo-key.card.json"

    r = runner.invoke(main, ["verify", str(card_path)])
    assert r.exit_code == 0 and "VERIFIED" in r.output, r.output

    r = runner.invoke(main, ["transform", "--key", str(card_path), "--in", str(tmp_path / "x.npy"), "--out", str(tmp_path / "y_hat.npy")])
    assert r.exit_code == 0, r.output
    np.testing.assert_allclose(np.load(tmp_path / "y_hat.npy"), Y, atol=1e-3)

    # second card in a sub-directory
    r = runner.invoke(main, ["fit", "--src", str(tmp_path / "x.npy"), "--tgt", str(tmp_path / "y.npy"), "--method", "ridge",
                             "--out", str(cards / "beta" / "ridge-key"), "--id", "ridge-key"])
    assert r.exit_code == 0, r.output
    idx = tmp_path / "registry" / "index.json"
    r = runner.invoke(main, ["build-index", "--cards-dir", str(cards), "--out", str(idx)])
    assert r.exit_code == 0, r.output
    index = json.loads(idx.read_text())
    assert index["n_cards"] == 2 and [c["id"] for c in index["cards"]] == ["demo-key", "ridge-key"]
    assert index["cards"][0]["card_path"] == "alpha/demo-key.card.json"
    assert index["cards"][0]["verification"] == {"schema_ok": True, "sha256_ok": True, "fixture_ok": True}

    # corrupt a card -> verify fails and build-index refuses to write
    bad = json.loads(card_path.read_text())
    bad["transform"]["fixture"]["expected_output_head"][0] += 1.0
    card_path.write_text(json.dumps(bad))
    r = runner.invoke(main, ["verify", str(card_path)])
    assert r.exit_code == 1 and "NOT VERIFIED" in r.output
    idx.unlink()
    r = runner.invoke(main, ["build-index", "--cards-dir", str(cards), "--out", str(idx)])
    assert r.exit_code != 0 and not idx.exists()
    # schema-invalid card
    bad["status"] = "nope"
    card_path.write_text(json.dumps(bad))
    r = runner.invoke(main, ["verify", str(card_path), "--json"])
    assert r.exit_code == 1 and json.loads(r.output)["schema_errors"]


def test_console_script_help():
    exe = Path(sys.executable).parent / "platoskey"
    if not exe.exists():
        pytest.skip("console script not installed")
    out = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0
    for cmd in ("verify", "fit", "transform", "eval-llm", "eval-embeddings", "build-index"):
        assert cmd in out.stdout
