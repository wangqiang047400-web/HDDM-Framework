set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL_DIR=${MODEL_DIR:-models}
OUTPUT_DIR=${OUTPUT_DIR:-results}
export PYTHONPATH="$PWD/mergekit${PYTHONPATH:+:$PYTHONPATH}"
for task in logic math commonsense semantics; do
    "${PYTHON:-python3}" -m mergekit.scripts.export_task_expert \
      --student "${STUDENT_MODEL:-$MODEL_DIR/student}" --adapter "$OUTPUT_DIR/adapters/$task" \
      --expert "$OUTPUT_DIR/experts/$task" --device "${DEVICE:-cpu}" --dtype "${DTYPE:-float32}"
done
"${PYTHON:-python3}" -m mergekit.scripts.run_merge \
    --student "${STUDENT_MODEL:-$MODEL_DIR/student}" --experts "$OUTPUT_DIR/experts" \
    --calibration "${DATA_DIR:-datas}/calibration" --work "$OUTPUT_DIR/work" \
    --output "$MODEL_DIR/merge" --device "${DEVICE:-cpu}" --dtype "${DTYPE:-float32}" \
    --config "${MERGE_CONFIG:-mergekit/task_adaptive_dynamic_merge.yaml}"
