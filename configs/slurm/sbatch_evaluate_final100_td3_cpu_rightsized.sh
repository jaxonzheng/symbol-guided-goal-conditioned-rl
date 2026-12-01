#!/bin/bash
#SBATCH --job-name=final100_td3
#SBATCH --partition=rleap_cpu_modern
#SBATCH --account=rleap
#SBATCH --qos=rleap_deadline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --array=0-99%8
#SBATCH --output=slurm_logs/final100_td3_%A_%a.out
#SBATCH --error=slurm_logs/final100_td3_%A_%a.err

set -euo pipefail

REPO_DIR="${PROJECT_ROOT}"
VENV_DIR="${VIRTUAL_ENV}"
PLANNER="${FAST_DOWNWARD_ROOT}/fast-downward.py"
RESULT_ROOT="${RESULT_ROOT:?Submit with a new RESULT_ROOT}"
SEED="${SLURM_ARRAY_TASK_ID}"
EPISODE_DIR="$RESULT_ROOT/td3_bc/seed_$SEED"
CHECKPOINT="$REPO_DIR/sbatch/slurm_train_logs/td3_bc_curriculum2/4926714/model/best"
NORMALIZATION="$REPO_DIR/sbatch/slurm_train_logs/td3_bc_curriculum2/4926714/model/state_normalization.npz"

mkdir -p "$EPISODE_DIR" "$REPO_DIR/slurm_logs"
cd "$REPO_DIR"
source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python pddl_scripts/run_symbolic_plan_deployment.py \
  --policy td3_bc \
  --checkpoint "$CHECKPOINT" \
  --normalization-path "$NORMALIZATION" \
  --device cpu \
  --domain "$REPO_DIR/pddl_file/curriculum_training_domain.pddl" \
  --goal-problem "$REPO_DIR/pddl_file/curriculum_problem_delta8.pddl" \
  --planner-cmd "$PLANNER" \
  --runtime-problem "$EPISODE_DIR/runtime_problem.pddl" \
  --plan-file "$EPISODE_DIR/sas_plan" \
  --seed "$SEED" \
  --preferred-first-object 0 \
  --total-horizon 2400 \
  --max-replans 3 \
  --primitive-horizon cluttered_pick=600 \
  --primitive-horizon place_sequence=600 \
  --evaluation-configuration matched_100ep_td3_bc \
  --evaluation-replanning with_replanning \
  --result-json "$EPISODE_DIR/result.json"

