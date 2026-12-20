set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL_DIR=${MODEL_DIR:-models}
args=(--data "${DATA_DIR:-datas}" --output "${OUTPUT_DIR:-results}" --config "${TRAIN_CONFIG:-scripts/hierarchical_distillation.yaml}" --dtype "${DTYPE:-float32}" --batch-size "${GEN_BATCH_SIZE:-1}")
if [[ -n "${TASK:-}" ]]; then args+=(--task "$TASK"); fi
if [[ "${VERIFY_ONLY:-0}" != 1 ]]; then
    "${PYTHON:-python3}" -m scripts.data_generation "${args[@]}" --model "${TEACHER_MODEL:-$MODEL_DIR/teacher}" --device "${TEACHER_DEVICE:-auto}" --max-tokens "${TEACHER_TOKENS:-1024}"
fi
"${PYTHON:-python3}" -m scripts.filter_answer "${args[@]}" --model "${VERIFIER_MODEL:-$MODEL_DIR/verifier}" --device "${VERIFIER_DEVICE:-auto}" --max-tokens "${VERIFIER_TOKENS:-128}"
