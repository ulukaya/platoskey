# Plato's Key Index (`platoskey.dev`)

**Independent, unofficial benchmark, compatibility matrix, and open registry for cross-model representation keys.**

Original Plato's Key research by Vivien Cheng, Jerry Liu, Morris Yau, and Chris Ré ([Stanford Hazy Research, Nov 25, 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)).

## Why this exists

Keys are cheap to fit (closed-form SVD/Procrustes or ridge in minutes). What is scarce is **reproducible measurement of what actually transfers and what breaks**:

- **LLM Base vs. Instruct:** Hazy Research tested base models (1.5B–27B) on single-hop factual recall and has not yet released code or a fact set. We publish a leak-filtered, subject-disjoint fact set, reproduce baseline results with strict controls (self-swap, shuffled, random orthogonal, mean-key), and directly test whether rigid rotations survive instruction tuning (raw vs. chat template) and base↔instruct transfers.
- **Embeddings Migration:** Existing benchmarks focus heavily on document translation. We reproduce reference cells and explicitly separate **query-side mapping into an untouched index** (`query_to_old_index`) from document translation (`doc_to_new_index`), always showing **both** old-native and new-native baselines.
- **Vision & Community Index:** Attributed, permanent Key Cards indexing community work across ComfyUI/diffusion encoders, vision models, and embeddings—always labeling **Independently Reproduced** vs. **Author-Reported** vs. **Failed / Limited**.

## Repository layout

- `spec/` — [Key Card v0 JSON Schema](spec/key-card-v0.schema.json) and [Specification](spec/SPEC.md)
- `packages/platoskey/` — Python SDK, universal loader (`.safetensors`, `nynxz`, `plato-maps`, `hanxiao` `.npz`), numerical fixture verifier, and reproducible LLM & BEIR evaluation harnesses
- `registry/cards/` — Versioned Key Card JSON manifests (verified runs + attributed community entries)
- `registry/index.json` — Compiled index consumed by the static web app
- `web/` — Static Compatibility Matrix & Key Card site (`platoskey.dev`)

## Quickstart

```bash
pip install -e packages/platoskey

# Verify a Key Card's schema, SHA256, and numerical I/O fixture
platoskey verify registry/cards/<card>.card.json

# Run an LLM factual-swap evaluation (with leak + outlier filters & controls)
platoskey eval-llm \
  --donor Qwen/Qwen2.5-1.5B \
  --recipient Qwen/Qwen2.5-0.5B \
  --regime base_to_base \
  --out-dir ./runs/qwen-gate

# Run an untouched-index query-mapping embedding migration eval on BEIR
platoskey eval-embeddings \
  --old-model intfloat/e5-large-v2 \
  --new-model BAAI/bge-base-en-v1.5 \
  --direction query_to_old_index \
  --dataset scifact \
  --out-dir ./runs/e5-bge-query
```

## Prior art & ecosystem

Plato's Key builds on a deep lineage of representation alignment research:
- **Cross-lingual Procrustes & hubness:** Smith et al. (2017), Conneau et al. (*MUSE*, 2018, CSLS rescoring)
- **Model stitching & relative representations:** Lenc & Vedaldi (2015), Bansal et al. (2021), Moschella et al. (2023)
- **Activation patching & inspection:** Patchscopes (Ghandeharioun et al., 2024)
- **Platonic Representation Hypothesis & embedding translation:** Huh et al. (2024), *vec2vec* (Jha et al., 2025)
- **Early community implementations indexed here:** [hanxiao/embedding-compatibility-adapters](https://github.com/hanxiao/embedding-compatibility-adapters), [allison-stack/embedding-migration](https://github.com/allison-stack/embedding-migration), [Nynxz/ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys), [brendanchatt/plato-maps](https://github.com/brendanchatt/plato-maps), [Sergei Parfenov](https://sergei-parfenov.com/blog/two-llms-can-trade-a-fact-with-one-rotation/), and [The Plato's Key File](https://platoskey.novcog.us.com/).

## Security & licensing note

Linear maps from proprietary embeddings into open embedding spaces weaken the assumption that stored vector embeddings cannot be inverted (see *vec2text* / *vec2vec*). Every Key Card records source model licenses and calibration provenance; we do not redistribute closed-API outputs without checking provider terms.
