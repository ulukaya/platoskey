# Plato's Key Card v0 (`0.1.0`)

Independent, unofficial specification for describing, verifying, and loading cross-model linear representation maps ("Plato's Keys") across LLM hidden states, text embeddings, and vision/diffusion encoders.

Inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau, and Ré, Nov 25, 2026), as well as prior work in cross-lingual Procrustes alignment (MUSE / Smith et al.), model stitching (Lenc & Vedaldi; Bansal et al.), relative representations, Patchscopes, and embedding translation (vec2vec).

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
