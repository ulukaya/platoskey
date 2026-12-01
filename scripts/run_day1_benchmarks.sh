#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/ulukaya/platoskey"
VENV="$ROOT/.venv/bin"
RUNS="$ROOT/artifacts/runs"
CARDS="$ROOT/registry/cards"
AUTHOR="Plato's Key Index (platoskey.dev)"

mkdir -p "$RUNS" "$CARDS"

# Copy already-completed Parfenov gate card if present
for f in "$RUNS"/gate-qwen25-1.5b-to-0.5b-base/*.card.json; do
  if [ -f "$f" ]; then
    cp "$f" "$CARDS/"
    chmod 644 "$CARDS/$(basename "$f")"
  fi
done

run_llm() {
  local slug="$1"
  local donor="$2"
  local recip="$3"
  local regime="$4"
  local out="$RUNS/$slug"
  if ls "$out"/*.card.json >/dev/null 2>&1; then
    echo "[SKIP] $slug already completed"
  else
    echo "=== [LLM] $slug ($donor -> $recip | $regime) ==="
    if "$VENV/platoskey" -v eval-llm \
      --donor "$donor" \
      --recipient "$recip" \
      --regime "$regime" \
      --max-facts 6000 \
      --layer-min-frac 0.15 \
      --layer-max-frac 0.60 \
      --layer-stride 2 \
      --max-val-pairs 200 \
      --author "$AUTHOR" \
      --out-dir "$out"; then
      echo "[OK] $slug"
    else
      echo "[FAIL] $slug" >&2
      return 0
    fi
  fi
  for f in "$out"/*.card.json; do
    if [ -f "$f" ]; then
      "$VENV/platoskey" verify "$f"
      cp "$f" "$CARDS/"
      chmod 644 "$CARDS/$(basename "$f")"
    fi
  done
}

run_emb() {
  local slug="$1"
  local old_m="$2"
  local new_m="$3"
  local dir="$4"
  local ds="$5"
  local extra="${6:-}"
  local out="$RUNS/$slug"
  if ls "$out"/*.card.json >/dev/null 2>&1; then
    echo "[SKIP] $slug already completed"
  else
    echo "=== [EMB] $slug ($old_m <-> $new_m | $dir | $ds) ==="
    if "$VENV/platoskey" -v eval-embeddings \
      --old-model "$old_m" \
      --new-model "$new_m" \
      --direction "$dir" \
      --dataset "$ds" \
      --calib ag_news \
      --n-calib 5000 \
      --author "$AUTHOR" \
      --out-dir "$out" \
      $extra; then
      echo "[OK] $slug"
    else
      echo "[FAIL] $slug" >&2
      return 0
    fi
  fi
  for f in "$out"/*.card.json; do
    if [ -f "$f" ]; then
      "$VENV/platoskey" verify "$f"
      cp "$f" "$CARDS/"
      chmod 644 "$CARDS/$(basename "$f")"
    fi
  done
}

# === TRACK 1 (FLAGSHIP): LLM BASE VS. INSTRUCT ACROSS 3 INDEPENDENT FAMILIES ===
# 1. Same-family Qwen2.5 Instruct (raw completion vs chat template) + Base->Instruct
run_llm "llm-qwen25-1.5b-it-to-0.5b-it-raw"  "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-0.5B-Instruct" "instruct_to_instruct_raw"
run_llm "llm-qwen25-1.5b-it-to-0.5b-it-chat" "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-0.5B-Instruct" "instruct_to_instruct_chat"
run_llm "llm-qwen25-1.5b-base-to-it"         "Qwen/Qwen2.5-1.5B"          "Qwen/Qwen2.5-1.5B-Instruct" "base_to_instruct"

# 2. Cross-family: SmolLM2-1.7B -> Qwen2.5-1.5B (Base->Base and Instruct->Instruct chat)
run_llm "llm-smollm2-1.7b-to-qwen25-1.5b-base" "HuggingFaceTB/SmolLM2-1.7B"          "Qwen/Qwen2.5-1.5B"          "base_to_base"
run_llm "llm-smollm2-1.7b-it-to-qwen25-1.5b-it-chat" "HuggingFaceTB/SmolLM2-1.7B-Instruct" "Qwen/Qwen2.5-1.5B-Instruct" "instruct_to_instruct_chat"

# 3. Cross-family: Gemma-2-2B -> Qwen2.5-1.5B (Base->Base and Instruct->Instruct chat)
run_llm "llm-gemma2-2b-to-qwen25-1.5b-base"     "google/gemma-2-2b"    "Qwen/Qwen2.5-1.5B"          "base_to_base"
run_llm "llm-gemma2-2b-it-to-qwen25-1.5b-it-chat" "google/gemma-2-2b-it" "Qwen/Qwen2.5-1.5B-Instruct" "instruct_to_instruct_chat"

# === TRACK 2 (SURGICAL): EMBEDDINGS UNTOUCHED-INDEX QUERY MAPPING & DOC TRANSLATION ===
run_emb "emb-e5-large-bge-base-query-scifact"  "intfloat/e5-large-v2" "BAAI/bge-base-en-v1.5" "query_to_old_index" "scifact"
run_emb "emb-e5-large-bge-base-doc-scifact"    "intfloat/e5-large-v2" "BAAI/bge-base-en-v1.5" "doc_to_new_index"   "scifact"
run_emb "emb-e5-large-bge-base-query-nfcorpus" "intfloat/e5-large-v2" "BAAI/bge-base-en-v1.5" "query_to_old_index" "nfcorpus"
run_emb "emb-e5-large-qwen3-0.6b-query-scifact" "intfloat/e5-large-v2" "Qwen/Qwen3-Embedding-0.6B" "query_to_old_index" "scifact"
run_emb "emb-minilm-bge-base-query-scifact"    "sentence-transformers/all-MiniLM-L6-v2" "BAAI/bge-base-en-v1.5" "query_to_old_index" "scifact"

echo "=== REBUILDING REGISTRY INDEX & WEB ==="
"$VENV/platoskey" build-index --cards-dir "$CARDS" --out "$ROOT/registry/index.json"
cd "$ROOT/web" && npm run build
echo "=== ALL DONE ==="
