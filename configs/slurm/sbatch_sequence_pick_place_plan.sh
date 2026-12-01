#!/bin/bash
#SBATCH --job-name=seq_pp_plan
#SBATCH --partition=rleap_cpu
#SBATCH --account=rleap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_logs/sequence_pick_place_plan_%j.out
#SBATCH --error=slurm_logs/sequence_pick_place_plan_%j.err

set -euo pipefail

source "${PIPELINE_CONFIG:-${PROJECT_ROOT}/configs/slurm/sequence_pick_place_config.sh}"

cd "$REPO_DIR"
mkdir -p slurm_logs
source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"

echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Stage: sample + plan"
echo "Start: $(date)"

symbolic_planner_args=(--symbolic-planner "${SYMBOLIC_PLANNER:-scripted}")
if [ "${SYMBOLIC_PLANNER:-scripted}" = "lama" ]; then
  symbolic_planner_args+=(
    --lama-planner-cmd "$LAMA_PLANNER_CMD"
    --lama-alias "${LAMA_ALIAS:-seq-sat-lama-2011}"
    --lama-plan-file "$LAMA_PLAN_FILE"
    --lama-timeout "${LAMA_TIMEOUT:-120}"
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
  --cluttered-pick-approach-mode staged_xy_then_z \
  --rrt-timeout "${RRT_TIMEOUT:-30}" \
  --stop-after planning

echo "End: $(date)"
