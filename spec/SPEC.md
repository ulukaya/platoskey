# Plato's Key Card v0 (`0.1.0`)

Independent, unofficial specification for describing, verifying, and loading cross-model linear representation maps ("Plato's Keys") across LLM hidden states, text embeddings, and vision/diffusion encoders.

Inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau, and Ré, Nov 25, 2026), as well as prior work in cross-lingual Procrustes alignment (MUSE / Smith et al.), model stitching (Lenc & Vedaldi; Bansal et al.), relative representations, Patchscopes, and embedding translation (vec2vec).

A key is two files: weights (`<name>.safetensors`) and a card (`<name>.card.json`). The card's structure is fixed by [key-card-v0.schema.json](key-card-v0.schema.json). This document fixes what the fields mean, precisely enough to write a second implementation without reading the Python one.

## Design Principles

1. **Wrap existing weights, don't force rehosting.**
   `safetensors` headers only allow string-to-string metadata. Key Card v0 puts structured compatibility, preprocessing, and evaluation evidence in a versioned sidecar JSON file (`*.card.json`), while supporting `.safetensors` (native, `nynxz/PlatoKeys`, `plato-maps`) and `.npz` (`hanxiao/embedding-compatibility-adapters`, never pickle).
2. **Declarative apply pipeline.**
   Centering, global scale, target-mean shift, and L2 normalization order materially change retrieval and patching accuracy. Every key declares its exact `apply_order` (e.g. `["center_src", "matmul_W", "scale", "add_mu_tgt"]` vs. `["l2_normalize_src", "center_src", "matmul_W", "l2_normalize_out"]`).
3. **Numerical I/O fixture.**
   Every locally produced key includes a deterministic seed + tiny input/output vector check (`atol = 1e-4`) to catch transposes, missing means, and wrong normalization order before evaluation.
4. **Baselines and failure modes are first-class.**
   No headline score without its denominator:
   - **LLM patching:** always report `self_swap`, `shuffled_control`, `random_orthogonal`, and `mean_key` alongside donor transfer accuracy, plus subject-disjoint splits, leak filtering, and outlier filtering.
   - **Embeddings migration:** always distinguish `query_to_old_index` (untouched index) vs. `doc_to_new_index` (re-index required), and report both `old_native` and `new_native` baselines plus `ridge` and `shuffled_control`.
   - **Verification tier:** every entry is explicitly labeled `verified_reproduced`, `verified_original`, `author_reported`, or `failed_or_limited`.
5. **Security note.**
   Linear maps from proprietary embeddings to open embeddings weaken the assumption that stored embeddings cannot be inverted (vec2text / vec2vec). Keys must record source licenses and calibration provenance.

## 1. Weights file

- Format: safetensors. Every tensor is IEEE-754 float32, little-endian, C order.
- `transform.tensor_names` maps a role to the name stored in the file. Roles: `W`, `mu_src`, `mu_tgt`, `scale`, `bias`. A role an op needs must be present; a role no op uses should be absent.
- Header metadata written by the reference implementation: `platoskey_card_id` and `schema_version`, with the metadata keys in sorted order and no other variation, so the same tensors always serialise to the same bytes.
- `transform.artifact_sha256` is the SHA-256 of the whole file, lowercase hex.

## 2. Applying a key

Vectors are rows. The input is one vector of length `d_in` or a batch `(n, d_in)`; arithmetic is done in float64. Start with `z = x` and run the ops of `transform.apply_order` left to right:

| Op | Effect | Tensor |
|---|---|---|
| `l2_normalize_src` | `z ← z / max(‖z‖₂, 1e-12)`, per row | none |
| `center_src` | `z ← z − mu_src` | `mu_src`, shape `(d_in,)` |
| `matmul_W` | `z ← z · W` when `matrix_orientation` is `row_vector_xW`, `W` shape `(d_in, d_out)`; `z ← W · z` (per row) when it is `col_vector_Wx`, `W` shape `(d_out, d_in)` | `W` |
| `scale` | `z ← s · z`; `s` is one number (shape `(1,)`) or one number per output dimension (shape `(d_out,)`) | `scale` |
| `add_bias` | `z ← z + bias` | `bias`, shape `(d_out,)` |
| `add_mu_tgt` | `z ← z + mu_tgt` | `mu_tgt`, shape `(d_out,)` |
| `l2_normalize_out` | same as `l2_normalize_src`, applied to the current `z` | none |

`matrix_orientation` defaults to `row_vector_xW`. An op not in this table, or an op whose tensor is missing or has another shape, is an error; nothing is skipped silently.

The Plato's Key map `ẑ_B = μ_B + s · R (z_A − μ_A)` is `["center_src", "matmul_W", "scale", "add_mu_tgt"]` with `W = Rᵀ`.

## 3. Fitting (`transform.method`)

Let `Xc`, `Yc` be the calibration matrices after optional L2 normalisation and centring, one sample per row.

- `orthogonal_procrustes`, `semi_orthogonal`, `scaled_procrustes`: `W = U Vᵀ` from the thin SVD `Xcᵀ Yc = U S Vᵀ`. `W` is orthogonal when `d_in = d_out`, and has orthonormal rows (`d_in < d_out`) or columns (`d_in > d_out`) otherwise. `scaled_procrustes` adds one global scale, in one of two modes:
  - `norm_ratio`: `s = ‖Yc‖_F / ‖Xc‖_F`. This is the scale of the original method: mapped states keep the recipient's overall spread.
  - `least_squares`: `s = trace(Wᵀ Xcᵀ Yc) / ‖Xc W‖_F²`, the scale that minimises `‖s · Xc W − Yc‖_F` for that `W`. It is never larger than the `norm_ratio` scale when `d_in ≤ d_out`.
  A card produced by the reference harness records which one in `evaluation.secondary_metrics.scale_mode`. Both produce the same file layout; only the stored number differs.
- `low_rank_svd`: as above, keeping the top `transform.rank` singular directions.
- `ridge`: `W = (Xcᵀ Xc + λI)⁻¹ Xcᵀ Yc` with `λ = transform.ridge_lambda`; `lstsq` is `λ = 0`.
- `multi_layer_ridge`, `trained_projector`, `composed`: maps that are not one closed-form linear fit. They can be indexed, but a card for them must say so and cannot claim the properties of a rotation.

## 4. Numerical fixture

`transform.fixture` lets a loader prove it applies the key the way its author did, without any model.

Input vector, for seed `k` and length `d_in`, with all arithmetic on unsigned 64-bit integers (splitmix64):

```
state = k
for i in 0 .. d_in − 1:
    state = state + 0x9E3779B97F4A7C15
    z = state
    z = (z XOR (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z XOR (z >> 27)) * 0x94D049BB133111EB
    z = z XOR (z >> 31)
    x[i] = (z >> 11) * 2⁻⁵³ * 2 − 1          # a float64 in [−1, 1)
```

For seed 0 the first 64-bit output is `0xE220A8397B1DCDAF`.

- `fixture.input_head`: the first values of `x`. A loader regenerates `x` and requires the head to match within `1e-12`.
- `fixture.expected_output_head`: the first values of the key applied to `x` (section 2), computed from the float32 tensors exactly as stored.
- A loader passes when every value matches within `fixture.atol` (default `1e-4`) plus a relative tolerance of `1e-4`.

A transposed `W`, a missing mean, a wrong scale or a swapped normalisation order all fail this check.

## 5. Verification

`platoskey verify <card>` passes when the card validates against the schema, the weights file has the card's SHA-256, and the fixture passes. When configured against a self-hosted hub (`--hub` / `PLATOSKEY_HUB_URL`), `platoskey pull` does the same before anything is written to the local cache.

`status` says who stands behind the evaluation: `verified_original` (the publisher ran it and published the per-example evidence), `verified_reproduced` (someone else repeated it), `author_reported` (a number quoted from its author), `failed_or_limited` (a documented failure). A self-hosted hub ignores self-declared `verified_*` on pushed cards and derives trust from attestations.

## 6. Evaluation block

- `score`, `ci_95`, `n_eval`: the primary metric on held-out data, its 95% interval, and the number of held-out examples.
- `baselines`: every other condition scored on the same examples. Two kinds matter when reading a score:
  - the **reference**, the same operation done without a cross-model map: `self_swap` for `donor_to_recipient_patch` (the recipient patched with its own state for the same fact, at the same layer), `old_native` for `query_to_old_index`, `new_native` for `doc_to_new_index`. A key is read as a share of its reference. The reference is measured, not a ceiling: a mapped donor state can do better than the recipient's own state at an early layer.
  - **controls**, what is left without the right map: `shuffled_control` (fit on shuffled pairs), `random_orthogonal`, `mean_key`, `unpatched`.
- `failure_modes`: where the author saw the key break. An empty list is a claim, not a default.
- `repro_command` is informational. A self-hosted hub drops it, and no tool executes it.

### Cards that can be re-run

A card records a protocol in `evaluation.secondary_metrics` when a harness can repeat its held-out test from the card alone. `platoskey reproduce` requires `protocol.harness` and refuses any other card.

| Key | `platoskey.llm_factual/3` | `platoskey.embeddings_beir/3` |
|---|---|---|
| `protocol.harness` | harness id | harness id |
| `protocol.seed` | split (seed 0 is the default split), pairing and bootstrap seed | calibration sampling and bootstrap seed |
| `protocol.max_facts` | facts kept after the leak filter, `0` for all | |
| `protocol.layer_min_frac`, `protocol.layer_max_frac` | searched depth range; the outlier filter covers it | |
| `protocol.outlier_ratio`, `protocol.outlier_k_mad` | massive-activation filter | |
| `protocol.dataset` | | BEIR dataset name |
| `protocol.prompts_sha256` | | fingerprint of the query and document prompts of both models |

A re-run also needs `donor.revision` and `recipient.revision` pinned to 40-character commits, `evaluation.dataset_hash`, and for LLM keys the endpoints' `layer` and `prompt_template`. It rebuilds the dataset and stops if the hash differs, loads the models with safetensors weights and without remote code, applies the published key, and reports whether its score lies inside `ci_95` (without an interval: within 0.02, or 5%, of `score`).
