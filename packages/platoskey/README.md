# platoskey

Python package and CLI for Key Card v0: fit, verify, load, evaluate and re-run cross-model linear representation maps ("Plato's Keys"). Independent and unofficial; Plato's Key is research by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré at [Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

A key is a `.safetensors` file plus a `.card.json` that says exactly how to apply it and what evidence backs it. The format is specified in `spec/SPEC.md` of the repository.

The package is not on PyPI yet. Install it from a clone of the repository:

```bash
pip install -e packages/platoskey                 # numpy, scipy, safetensors, click
pip install -e "packages/platoskey[llm]"          # adds torch and transformers for eval-llm and reproduce
pip install -e "packages/platoskey[embeddings]"   # adds sentence-transformers for eval-embeddings and reproduce
```

## Fit and verify a key from paired vectors

```bash
platoskey fit --src old.npy --tgt new.npy --out keys/my-key --donor-model org/old --recipient-model org/new
platoskey verify keys/my-key.card.json        # schema, SHA-256 of the weights, numerical fixture
platoskey transform --key keys/my-key.card.json --in vectors.npy --out mapped.npy
```

```python
from platoskey import load_key

key = load_key("keys/my-key.card.json")       # raises unless the file is exactly what the card describes
mapped = key.apply(vectors)                   # (n, d_in) -> (n, d_out)
```

`load_key` also reads third-party `.safetensors` and `.npz` maps (`plato-maps`, `nynxz/PlatoKeys`, `hanxiao/embedding-compatibility-adapters`), never with pickle.

## Verify and reproduce a local key card

```bash
platoskey verify registry/cards/bge-base-to-minilm-query-scifact-index.card.json
platoskey reproduce registry/cards/bge-base-to-minilm-query-scifact-index.card.json
```

`reproduce` fits nothing. It validates the dataset against an explicit allow-list and stops if its hash differs from the card's, loads both models at the commits the card pins (safetensors weights, no remote code), applies the key, and prints whether your score lies inside the card's 95% interval. It works for cards written by the two harnesses below. (Optional hub commands `pull`, `push`, `login` and `attest` require `--hub <url>` or `PLATOSKEY_HUB_URL`; no default public hub is configured.)

## Evaluate a pair of models

```bash
# One donor hidden state patched into the recipient; layers chosen on validation, test scored once.
platoskey eval-llm --donor Qwen/Qwen2.5-1.5B --recipient Qwen/Qwen2.5-0.5B --regime base_to_base --out-dir runs/qwen

# Search an index built by the old model with queries from the new one, calibrated on a sample of that index.
platoskey eval-embeddings --old-model sentence-transformers/all-MiniLM-L6-v2 --new-model BAAI/bge-base-en-v1.5 \
  --direction query_to_old_index --dataset scifact --calib index_sample --n-calib 1000 --out-dir runs/minilm
```

Each run writes the key, its card, a per-example log and a summary. The card reports the score next to its reference (self-swap, or the index's own model) and its controls (shuffled pairs, a random rotation, the mean), how many layer pairs tie with the selected one, and whether the selection sits on the edge of the searched range.

## Security

Weights are read with safetensors only. A card's shell text is never executed. Hub tokens are stored per origin with mode 0600 and sent only to that origin. `reproduce` and `attest` refuse cards whose models are not pinned to a commit.

Apache-2.0.
