#!/usr/bin/env bash
# Enhanced_Index_GraphRAG — smoke / fast verification (handover)
# Same methods as main_scripts.sh (Naive / LightRAG / ISI / ISI+SER / SER /
# Step Decompose / Pure LLM), but with --qa_dataset_fast_test (2 docs + 2 QA)
# and a smaller ISI ratio. For full experiments use main_scripts.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

# Smoke: one dataset is enough to verify the full method set
DATA_TYPES=("ENR")
LIGHTRAG_MODE="mix"
THRESHOLDS=(0.9)
# Smaller than main (50): enough to exercise ISI without full corpus
RATIOS=(10)
TEXT_MODE="name_desc"
CONFIG_YML="$PROJECT_ROOT/config.yml"
# Read model.ollama_url from config.yml; override with OLLAMA_URL=... if set
OLLAMA_URL="${OLLAMA_URL:-$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model']['ollama_url'])" "$CONFIG_YML")}"
MODELS=("")

ENR_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv"
TST_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/TST/Timeline_QA_20260418_090428_50_0_50.csv"
TST_FULL_QA_50_0_50="$PROJECT_ROOT/Data/Ragas_GEN/TST_FULL/Timeline_QA_20260418_063238_50_0_50.csv"

FAST_ARGS=(--qa_dataset_fast_test)

for DATA_TYPE in "${DATA_TYPES[@]}"; do
  case "$DATA_TYPE" in
    ENR) SELECTED_QA_CSV="$ENR_QA_50_0_50" ;;
    TST) SELECTED_QA_CSV="$TST_QA_50_0_50" ;;
    TST_FULL) SELECTED_QA_CSV="$TST_FULL_QA_50_0_50" ;;
    *) echo "Unknown DATA_TYPE=$DATA_TYPE"; exit 1 ;;
  esac

  echo "▶ [SMOKE] data_type=$DATA_TYPE | qa_csv=$SELECTED_QA_CSV"
  echo "▶ [SMOKE] fast_test: 2 docs build + 2 QA | ISI r${RATIOS[0]}"

  for MODEL in "${MODELS[@]}"; do
    if [ -n "$MODEL" ]; then
      LLM_ARGS=(--llm_model "$MODEL")
      POSTFIX_MODEL_PREFIX="${MODEL}_"
    else
      LLM_ARGS=()
      POSTFIX_MODEL_PREFIX=""
    fi

    echo "=================================================="
    echo "[SMOKE] Naive"
    echo "=================================================="
    python run_evaluation.py \
      --graph_type lightrag \
      --lightrag_mode naive \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}smoke_Naive" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only \
      "${FAST_ARGS[@]}"

    echo "=================================================="
    echo "[SMOKE] LightRAG"
    echo "=================================================="
    python run_evaluation.py \
      --graph_type lightrag \
      --lightrag_mode "$LIGHTRAG_MODE" \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}smoke_LightRAG" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only \
      "${FAST_ARGS[@]}"

    for RATIO in "${RATIOS[@]}"; do
      EVOLUTION_RATIO="$(python3 -c "print($RATIO/100)")"

      echo "=================================================="
      echo "[SMOKE] ISI (Iterative Schema Induction) r${RATIO}"
      echo "=================================================="
      python run_evaluation.py \
        --graph_type lightrag \
        --schema_method iterative_schema_induction \
        --lightrag_mode "$LIGHTRAG_MODE" \
        --evolution_ratio "$EVOLUTION_RATIO" \
        --data_type "$DATA_TYPE" \
        --qa_csv "$SELECTED_QA_CSV" \
        "${LLM_ARGS[@]}" \
        --postfix "${POSTFIX_MODEL_PREFIX}smoke_isi_r${RATIO}" \
        --ollama_url "$OLLAMA_URL" \
        --eval_metrics_mode kfc_only \
        "${FAST_ARGS[@]}"

      for THRESHOLD in "${THRESHOLDS[@]}"; do
        echo "=================================================="
        echo "[SMOKE] ISI+SER r${RATIO} t${THRESHOLD}"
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
          "${FAST_ARGS[@]}"
      done
    done

    for THRESHOLD in "${THRESHOLDS[@]}"; do
      echo "=================================================="
      echo "[SMOKE] SER t${THRESHOLD}"
      echo "=================================================="
      python run_evaluation.py \
        --graph_type lightrag \
        --lightrag_mode "$LIGHTRAG_MODE" \
        --data_type "$DATA_TYPE" \
        --plugin_simmerge \
        --simmerge_threshold "$THRESHOLD" \
        --simmerge_text_mode "$TEXT_MODE" \
        --qa_csv "$SELECTED_QA_CSV" \
        "${LLM_ARGS[@]}" \
        --postfix "${POSTFIX_MODEL_PREFIX}smoke_SER_${THRESHOLD}" \
        --ollama_url "$OLLAMA_URL" \
        --eval_metrics_mode kfc_only \
        "${FAST_ARGS[@]}"
    done

    echo "=================================================="
    echo "[SMOKE] Step Decompose"
    echo "=================================================="
    python run_evaluation.py \
      --adv_vector_method step_decompose \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      --top_k 20 \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}smoke_StepDecompose" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only \
      "${FAST_ARGS[@]}"

    echo "=================================================="
    echo "[SMOKE] Pure LLM"
    echo "=================================================="
    python run_evaluation.py \
      --pure_llm \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}smoke_PureLLM" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only \
      "${FAST_ARGS[@]}"

  done
done

echo "✅ [SMOKE] done. Results under results/test/<data_type>/"
