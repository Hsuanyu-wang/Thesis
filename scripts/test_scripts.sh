#!/usr/bin/env bash
# Enhanced_Index_GraphRAG — smoke / demo run (handover)
# Covers: schema induction (ISI) → graph build → SER (simmerge) → QA eval
# Uses --qa_dataset_fast_test: 2 docs for graph build, 2 QA questions only.
# Does NOT run the full corpus; for full experiments use main_scripts.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

DATA_TYPES=("ENR")
LIGHTRAG_MODE="mix"
THRESHOLDS=(0.9)
# Small ratio so ISI only samples a slice of the corpus (demo, not full induction)
RATIOS=(10)
TEXT_MODE="name_desc"
CONFIG_YML="$PROJECT_ROOT/config.yml"
OLLAMA_URL="${OLLAMA_URL:-$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model']['ollama_url'])" "$CONFIG_YML")}"
MODELS=("")

ENR_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv"
TST_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/TST/Timeline_QA_20260418_090428_50_0_50.csv"
TST_FULL_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/TST_FULL/Timeline_QA_20260418_063238_50_0_50.csv"

for DATA_TYPE in "${DATA_TYPES[@]}"; do
  case "$DATA_TYPE" in
    ENR) SELECTED_QA_CSV="$ENR_QA_50_0_50" ;;
    TST) SELECTED_QA_CSV="$TST_QA_50_0_50" ;;
    TST_FULL) SELECTED_QA_CSV="$TST_FULL_QA_50_0_50" ;;
    *) echo "Unknown DATA_TYPE=$DATA_TYPE"; exit 1 ;;
  esac

  echo "▶ [SMOKE] data_type=$DATA_TYPE | qa_csv=$SELECTED_QA_CSV"
  echo "▶ [SMOKE] fast_test: 2 docs build + 2 QA | ISI r${RATIOS[0]} + SER"

  for MODEL in "${MODELS[@]}"; do
    if [ -n "$MODEL" ]; then
      LLM_ARGS=(--llm_model "$MODEL")
      POSTFIX_MODEL_PREFIX="${MODEL}_"
    else
      LLM_ARGS=()
      POSTFIX_MODEL_PREFIX=""
    fi

    for RATIO in "${RATIOS[@]}"; do
      EVOLUTION_RATIO="$(python3 -c "print($RATIO/100)")"

      for THRESHOLD in "${THRESHOLDS[@]}"; do
        echo "=================================================="
        echo "[SMOKE] ISI+SER r${RATIO} t${THRESHOLD} (fast_test)"
        echo "=================================================="
        python run_evaluation.py \
          --graph_type lightrag \
          --schema_method iterative_schema_induction \
          --lightrag_mode "$LIGHTRAG_MODE" \
          --evolution_ratio "$EVOLUTION_RATIO" \
          --data_type "$DATA_TYPE" \
          --plugin_simmerge \
          --simmerge_threshold "$THRESHOLD" \
          --simmerge_text_mode "$TEXT_MODE" \
          --qa_csv "$SELECTED_QA_CSV" \
          "${LLM_ARGS[@]}" \
          --postfix "${POSTFIX_MODEL_PREFIX}smoke_isi_r${RATIO}_SER_${THRESHOLD}" \
          --ollama_url "$OLLAMA_URL" \
          --eval_metrics_mode kfc_only \
          --qa_dataset_fast_test
      done
    done
  done
done

echo "✅ [SMOKE] done. Results under results/test/<data_type>/"
