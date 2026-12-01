#!/bin/bash
#SBATCH --job-name=final100_scrl
#SBATCH --partition=rleap_gpu_24gb
#SBATCH --account=rleap
#SBATCH --qos=rleap_deadline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --gres=shard:1
#SBATCH --time=00:20:00
#SBATCH --array=0-99%4
#SBATCH --output=slurm_logs/final100_scrl_%A_%a.out
#SBATCH --error=slurm_logs/final100_scrl_%A_%a.err

set -euo pipefail

REPO_DIR="${PROJECT_ROOT}"
VENV_DIR="${VIRTUAL_ENV}"
PLANNER="${FAST_DOWNWARD_ROOT}/fast-downward.py"
RESULT_ROOT="${RESULT_ROOT:?Submit with a new RESULT_ROOT}"
SEED="${SLURM_ARRAY_TASK_ID}"
EPISODE_DIR="$RESULT_ROOT/scrl/seed_$SEED"
CHECKPOINT="$REPO_DIR/sbatch/slurm_train_logs/sequence_pick_place_curriculum2_lama_h1200_threshold0p1/4558536/experiments/train_eval_stable_contrastive_rl/run0/id0/best.pt"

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
  --policy scrl \
  --checkpoint "$CHECKPOINT" \
  --device cuda \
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
  --evaluation-configuration matched_100ep_scrl \
  --evaluation-replanning with_replanning \
  --result-json "$EPISODE_DIR/result.json"

