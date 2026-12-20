set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL_DIR=${MODEL_DIR:-models}
OUTPUT_DIR=${OUTPUT_DIR:-results}
"${PYTHON:-python3}" lm-evaluation-harness/lm_eval/__main__.py \
  --model "${EVAL_MODEL:-$MODEL_DIR/merge}" --dtype "${DTYPE:-float32}" \
  --tasks "${EVAL_TASKS:-all}" --data "${DATA_DIR:-datas}/test" \
  --output_path "${EVAL_OUTPUT:-$OUTPUT_DIR/evaluation}" --device "${DEVICE:-cpu}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-512}" "$@"
