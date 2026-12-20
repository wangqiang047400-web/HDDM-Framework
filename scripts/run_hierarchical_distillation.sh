set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
cd "$PROJECT_ROOT"
DATA_DIR=${DATA_DIR:-datas}
MODEL_DIR=${MODEL_DIR:-models}
OUTPUT_DIR=${OUTPUT_DIR:-results}
tasks=(logic math commonsense semantics)
if [[ -n "${TASK:-}" ]]; then tasks=("$TASK"); fi
for task in "${tasks[@]}"; do
    case "$task" in logic|math|commonsense|semantics) ;; *) exit 2 ;; esac
    "${PYTHON:-python3}" -m scripts.hierarchical_distillation \
      --task "$task" --input "$DATA_DIR/train/$task.jsonl" \
      --teacher "${TEACHER_MODEL:-$MODEL_DIR/teacher}" --student "${STUDENT_MODEL:-$MODEL_DIR/student}" \
      --output "$OUTPUT_DIR/adapters/$task" --device "${DEVICE:-cpu}" \
      --teacher-device "${TEACHER_DEVICE:-auto}" --dtype "${DTYPE:-float32}" \
      --config "${TRAIN_CONFIG:-scripts/hierarchical_distillation.yaml}"
done
