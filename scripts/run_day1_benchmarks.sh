#!/usr/bin/env bash
# Runs every benchmark behind the registry's verified cards: 8 LLM pairs and 5 embedding pairs
# (each embedding pair under out-of-domain and own-index calibration).
#
# The harness code that runs is the checkout this script lives in. Results go to
# $PLATOSKEY_OUT/$PLATOSKEY_RUNS/<card id>/ (default: artifacts/runs in the same checkout), one
# directory per card, with the full output of each run in run.log. Finished runs are skipped, so
# the script can be re-run after an interruption. Expect hours on a laptop GPU.
#
# Every benchmark runs once per seed in $SEEDS (default "0 1 2"). Seed 0 is the published card;
# the others go to <card id>--s<seed>/ and are published as replicates of that card.
#
#   scripts/run_day1_benchmarks.sh            # everything
#   scripts/run_day1_benchmarks.sh emb        # embeddings only
#   scripts/run_day1_benchmarks.sh llm        # LLM pairs only
#
# Then: python scripts/publish_registry.py --runs <runs dir> && python scripts/analyze_runs.py
set -uo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${PLATOSKEY_OUT:-$SRC}"
PYTHON="${PYTHON:-$OUT/.venv/bin/python}"
ONLY="${1:-all}"
RUNS="${PLATOSKEY_RUNS:-artifacts/runs}"
SEEDS="${SEEDS:-0 1 2}"
SEED=0
EMB_CACHE="artifacts/cache/emb"
AUTHOR="Plato's Key Index (platoskey.dev)"
LLM_BATCH="${LLM_BATCH:-128}"
FAILED=()

cd "$OUT" || exit 1
mkdir -p "$RUNS" "$EMB_CACHE"

platoskey() { PYTHONPATH="$SRC/packages/platoskey/src" "$PYTHON" -m platoskey.cli "$@"; }

# Model commits the published cards are pinned to.
rev() {
  case "$1" in
    Qwen/Qwen2.5-0.5B) echo 060db6499f32faf8b98477b0a26969ef7d8b9987 ;;
    Qwen/Qwen2.5-0.5B-Instruct) echo 7ae557604adf67be50417f59c2c2f167def9a775 ;;
    Qwen/Qwen2.5-1.5B) echo 8faed761d45a263340a0528343f099c05c9a4323 ;;
    Qwen/Qwen2.5-1.5B-Instruct) echo 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 ;;
    HuggingFaceTB/SmolLM2-1.7B) echo effd688a12921b4cc83e3312b6feb579f70f9c71 ;;
    HuggingFaceTB/SmolLM2-1.7B-Instruct) echo 31b70e2e869a7173562077fd711b654946d38674 ;;
    google/gemma-2-2b) echo c5ebcd40d208330abc697524c919956e692655cf ;;
    google/gemma-2-2b-it) echo 299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8 ;;
    intfloat/e5-large-v2) echo f169b11e22de13617baa190a028a32f3493550b6 ;;
    BAAI/bge-base-en-v1.5) echo a5beb1e3e68b9ab74eb54cfd186867f64f240e1a ;;
    sentence-transformers/all-MiniLM-L6-v2) echo 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 ;;
    Qwen/Qwen3-Embedding-0.6B) echo 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 ;;
    *) echo "no pinned revision for $1" >&2; return 1 ;;
  esac
}

finish() {
  local slug="$1" status="$2" out="$RUNS/$1"
  if [ "$status" -eq 0 ] && platoskey verify "$out/$slug.card.json" >> "$out/run.log" 2>&1; then
    echo "[OK]   $slug  $(date '+%H:%M:%S')"
  else
    echo "[FAIL] $slug  (see $out/run.log)"
    FAILED+=("$slug")
  fi
}

# Card id for the current seed: the bare id for seed 0, <id>--s<seed> otherwise.
seeded() { if [ "$SEED" = 0 ]; then echo "$1"; else echo "$1--s$SEED"; fi; }

run_llm() {
  local slug donor="$2" recip="$3" regime="$4" out
  slug="$(seeded "$1")"; out="$RUNS/$slug"
  if [ -f "$out/$slug.card.json" ]; then echo "[SKIP] $slug"; return; fi
  mkdir -p "$out"
  echo "[RUN]  $slug  ($donor -> $recip, $regime)  $(date '+%H:%M:%S')"
  platoskey -v eval-llm \
    --donor "$donor" --donor-revision "$(rev "$donor")" \
    --recipient "$recip" --recipient-revision "$(rev "$recip")" \
    --regime "$regime" --max-facts 0 --max-val-pairs 400 --batch-size "$LLM_BATCH" --seed "$SEED" \
    --id "$slug" --author "$AUTHOR" --out-dir "$out" > "$out/run.log" 2>&1
  finish "$slug" $?
}

run_emb() {
  local slug old="$2" new="$3" direction="$4" dataset="$5" calib="$6" n_calib="$7" sweep="$8" out
  slug="$(seeded "$1")"; out="$RUNS/$slug"
  if [ -f "$out/$slug.card.json" ]; then echo "[SKIP] $slug"; return; fi
  mkdir -p "$out"
  echo "[RUN]  $slug  ($old index, $new queries/docs, $direction, $dataset, $calib)  $(date '+%H:%M:%S')"
  platoskey -v eval-embeddings \
    --old-model "$old" --old-revision "$(rev "$old")" \
    --new-model "$new" --new-revision "$(rev "$new")" \
    --direction "$direction" --dataset "$dataset" \
    --calib "$calib" --n-calib "$n_calib" --calib-sweep "$sweep" --seed "$SEED" \
    --cache-dir "$EMB_CACHE" --id "$slug" --author "$AUTHOR" --out-dir "$out" > "$out/run.log" 2>&1
  finish "$slug" $?
}

# Each embedding pair twice: 5,000 general-news texts, and 1,000 documents sampled from the index itself.
emb_pair() {
  local slug="$1" old="$2" new="$3" direction="$4" dataset="$5"
  run_emb "$slug"       "$old" "$new" "$direction" "$dataset" ag_news      5000 "500,1000,2000"
  run_emb "$slug-index" "$old" "$new" "$direction" "$dataset" index_sample 1000 "100,250,500"
}

for SEED in $SEEDS; do
echo "== seed $SEED"
if [ "$ONLY" = all ] || [ "$ONLY" = emb ]; then
  emb_pair bge-base-to-e5-large-query-scifact   intfloat/e5-large-v2 BAAI/bge-base-en-v1.5 query_to_old_index scifact
  emb_pair e5-large-to-bge-base-doc-scifact     intfloat/e5-large-v2 BAAI/bge-base-en-v1.5 doc_to_new_index   scifact
  emb_pair bge-base-to-e5-large-query-nfcorpus  intfloat/e5-large-v2 BAAI/bge-base-en-v1.5 query_to_old_index nfcorpus
  emb_pair qwen3-0.6b-to-e5-large-query-scifact intfloat/e5-large-v2 Qwen/Qwen3-Embedding-0.6B query_to_old_index scifact
  emb_pair bge-base-to-minilm-query-scifact     sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-base-en-v1.5 query_to_old_index scifact
fi

if [ "$ONLY" = all ] || [ "$ONLY" = llm ]; then
  # Same family, Qwen2.5: base, instruct as raw completion, instruct under the chat template, base into instruct.
  run_llm qwen2.5-1.5b-to-0.5b-base    Qwen/Qwen2.5-1.5B          Qwen/Qwen2.5-0.5B          base_to_base
  run_llm qwen2.5-1.5b-to-0.5b-it-raw  Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct instruct_to_instruct_raw
  run_llm qwen2.5-1.5b-to-0.5b-it-chat Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct instruct_to_instruct_chat
  run_llm qwen2.5-1.5b-base-to-it      Qwen/Qwen2.5-1.5B          Qwen/Qwen2.5-1.5B-Instruct base_to_instruct
  # Across families: SmolLM2 and Gemma-2 into Qwen2.5, base and instruct.
  run_llm smollm2-1.7b-to-qwen2.5-1.5b-base HuggingFaceTB/SmolLM2-1.7B          Qwen/Qwen2.5-1.5B          base_to_base
  run_llm smollm2-1.7b-to-qwen2.5-1.5b-it   HuggingFaceTB/SmolLM2-1.7B-Instruct Qwen/Qwen2.5-1.5B-Instruct instruct_to_instruct_chat
  run_llm gemma2-2b-to-qwen2.5-1.5b-base    google/gemma-2-2b    Qwen/Qwen2.5-1.5B          base_to_base
  run_llm gemma2-2b-to-qwen2.5-1.5b-it      google/gemma-2-2b-it Qwen/Qwen2.5-1.5B-Instruct instruct_to_instruct_chat
fi

done

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "ALL DONE  $(date '+%H:%M:%S')"
