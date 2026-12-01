#!/bin/bash
#SBATCH --job-name=seq_pp_pkl
#SBATCH --partition=rleap_cpu
#SBATCH --account=rleap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_logs/sequence_pick_place_convert_%j.out
#SBATCH --error=slurm_logs/sequence_pick_place_convert_%j.err

set -euo pipefail

source "${PIPELINE_CONFIG:-${PROJECT_ROOT}/configs/slurm/sequence_pick_place_config.sh}"

cd "$REPO_DIR"
mkdir -p slurm_logs
source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Stage: convert JSON to PKL + generate eval goals"
echo "Start: $(date)"

conversion_args=(--output-pkl "$OUTPUT_PKL")
if [ -f "$OUTPUT_PKL" ]; then
  echo "Existing PKL found: $OUTPUT_PKL"
  echo "Skipping PKL conversion and generating eval goals only."
  conversion_args=(--skip-conversion)
fi

symbolic_planner_args=(--symbolic-planner "${SYMBOLIC_PLANNER:-scripted}")
if [ "${SYMBOLIC_PLANNER:-scripted}" = "lama" ]; then
  symbolic_planner_args+=(
    --lama-planner-cmd "$LAMA_PLANNER_CMD"
    --lama-alias "${LAMA_ALIAS:-seq-sat-lama-2011}"
    --lama-plan-file "$LAMA_PLAN_FILE"
    --lama-timeout "${LAMA_TIMEOUT:-120}"
  )
fi

final_hold_args=()
if [ -n "${EXTEND_FINAL_HOLD_TO:-}" ]; then
  final_hold_args+=(--extend-final-hold-to "$EXTEND_FINAL_HOLD_TO")
fi

pick_gripper_args=()
if [ -n "${FORCE_GRIPPER_AFTER_PICK_ALIGNED:-}" ]; then
  pick_gripper_args+=(
    --force-gripper-after-pick-aligned "$FORCE_GRIPPER_AFTER_PICK_ALIGNED"
    --pick-aligned-action-offset "${PICK_ALIGNED_ACTION_OFFSET:-0}"
  )
fi

place_gripper_args=()
if [ -n "${FORCE_GRIPPER_AFTER_PLACE_READY-0.1}" ]; then
  place_gripper_args+=(
    --force-gripper-after-place-ready "${FORCE_GRIPPER_AFTER_PLACE_READY-0.1}"
    --place-ready-action-offset "${PLACE_READY_ACTION_OFFSET:-0}"
  )
fi

python pddl_scripts/generate_dataset_pipeline.py \
  --sequence-mode pick-place-goal \
  "${symbolic_planner_args[@]}" \
  --problem-file "$PROBLEM_FILE" \
  --domain-file "$DOMAIN_FILE" \
  --num-objects "$NUM_OBJECTS" \
  --scene-xml "${SCENE_XML:-simple_scene.xml}" \
  --sequence-target-trajectories "$NUM_SEQUENCE_CANDIDATES" \
  --target-trajectories "$TARGET_SEQUENCE_TRAJECTORIES" \
  --primitive-steps "$PRIMITIVE_STEPS" \
  --align-steps "${ALIGN_STEPS:-$PRIMITIVE_STEPS}" \
  --pick-steps "${PICK_STEPS:-$PRIMITIVE_STEPS}" \
  --move-align-steps "${MOVE_ALIGN_STEPS:-$PRIMITIVE_STEPS}" \
  --place-steps "${PLACE_STEPS:-$PRIMITIVE_STEPS}" \
  --sample-json "$SAMPLE_JSON" \
  --trajectory-json "$TRAJECTORY_JSON" \
  --skip-planning \
  "${conversion_args[@]}" \
  --eval-goals "$EVAL_GOALS" \
  --eval-sample-json "$EVAL_SAMPLE_JSON" \
  --eval-num-goals "$NUM_EVAL_GOALS" \
  --eval-task-stage "${ENV_TASK_STAGE:-$TASK_NAME}" \
  --imsize 48 \
  --camera-name left_front_view \
  --num-workers "$PKL_NUM_WORKERS" \
  --mujoco-gl egl \
  --no-final-hold \
  --cluttered-pick-approach-mode staged_xy_then_z \
  "${pick_gripper_args[@]}" \
  "${final_hold_args[@]}" \
  "${place_gripper_args[@]}" \
  --stop-after eval-goals

echo "End: $(date)"
