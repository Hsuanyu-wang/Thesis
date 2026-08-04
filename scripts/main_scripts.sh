#!/usr/bin/env bash
# Enhanced_Index_GraphRAG — main experiment driver (handover)
# Methods: LightRAG naive/mix, ISI (Iterative Schema Induction), SER, ISI+SER,
#          LlamaIndex Step Decompose, Pure LLM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

DATA_TYPES=("ENR" "TST" "TST_FULL")
LIGHTRAG_MODE="mix"
THRESHOLDS=(0.9)
RATIOS=(50)
TEXT_MODE="name_desc"
CONFIG_YML="$PROJECT_ROOT/config.yml"
# Read model.ollama_url from config.yml; override with OLLAMA_URL=... if set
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

  echo "▶ data_type=$DATA_TYPE | qa_csv=$SELECTED_QA_CSV"

  for MODEL in "${MODELS[@]}"; do
    if [ -n "$MODEL" ]; then
      LLM_ARGS=(--llm_model "$MODEL")
      POSTFIX_MODEL_PREFIX="${MODEL}_"
    else
      LLM_ARGS=()
      POSTFIX_MODEL_PREFIX=""
    fi

    echo "=================================================="
    echo "NAIVE 50_0_50"
    echo "=================================================="
    python run_evaluation.py \
      --graph_type lightrag \
      --lightrag_mode naive \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}50_0_50" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only

    echo "=================================================="
    echo "MIX 50_0_50"
    echo "=================================================="
    python run_evaluation.py \
      --graph_type lightrag \
      --lightrag_mode "$LIGHTRAG_MODE" \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}50_0_50" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only

    for RATIO in "${RATIOS[@]}"; do
      EVOLUTION_RATIO="$(python3 -c "print($RATIO/100)")"

      echo "=================================================="
      echo "ISI (Iterative Schema Induction) r${RATIO} 50_0_50"
      echo "=================================================="
      python run_evaluation.py \
        --graph_type lightrag \
        --schema_method iterative_schema_induction \
        --lightrag_mode "$LIGHTRAG_MODE" \
        --evolution_ratio "$EVOLUTION_RATIO" \
        --data_type "$DATA_TYPE" \
        --qa_csv "$SELECTED_QA_CSV" \
        "${LLM_ARGS[@]}" \
        --postfix "${POSTFIX_MODEL_PREFIX}isi_r${RATIO}_50_0_50" \
        --ollama_url "$OLLAMA_URL" \
        --eval_metrics_mode kfc_only

      for THRESHOLD in "${THRESHOLDS[@]}"; do
        echo "=================================================="
        echo "ISI+SER r${RATIO} t${THRESHOLD} 50_0_50"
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
          --postfix "${POSTFIX_MODEL_PREFIX}isi_r${RATIO}_SER_${THRESHOLD}_50_0_50" \
          --ollama_url "$OLLAMA_URL" \
          --eval_metrics_mode kfc_only
      done
    done

    for THRESHOLD in "${THRESHOLDS[@]}"; do
      echo "=================================================="
      echo "SER t${THRESHOLD} 50_0_50"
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
        --postfix "${POSTFIX_MODEL_PREFIX}SER_${THRESHOLD}_50_0_50" \
        --ollama_url "$OLLAMA_URL" \
        --eval_metrics_mode kfc_only
    done

    echo "=================================================="
    echo "Step Decompose 50_0_50"
    echo "=================================================="
    python run_evaluation.py \
      --adv_vector_method step_decompose \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      --top_k 20 \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}StepDecompose_50_0_50" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only

    echo "=================================================="
    echo "Pure LLM 50_0_50"
    echo "=================================================="
    python run_evaluation.py \
      --pure_llm \
      --data_type "$DATA_TYPE" \
      --qa_csv "$SELECTED_QA_CSV" \
      "${LLM_ARGS[@]}" \
      --postfix "${POSTFIX_MODEL_PREFIX}PureLLM_50_0_50" \
      --ollama_url "$OLLAMA_URL" \
      --eval_metrics_mode kfc_only

  done
done
