#!/bin/bash
#SBATCH --job-name=flat_scrl100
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
#SBATCH --output=slurm_logs/flat_scrl100_%A_%a.out
#SBATCH --error=slurm_logs/flat_scrl100_%A_%a.err

set -euo pipefail

REPO_DIR="${PROJECT_ROOT}"
VENV_DIR="${VIRTUAL_ENV}"
RESULT_ROOT="${RESULT_ROOT:?Submit with the isolated flat-SCRL RESULT_ROOT}"
SEED="${SLURM_ARRAY_TASK_ID}"
EPISODE_DIR="$RESULT_ROOT/flat_scrl/seed_$SEED"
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

python pddl_scripts/run_flat_scrl_deployment.py \
  --checkpoint "$CHECKPOINT" \
  --goal-problem "$REPO_DIR/pddl_file/curriculum_problem_delta8.pddl" \
  --device cuda \
  --seed "$SEED" \
  --total-horizon 2400 \
  --trace-stride 25 \
  --result-json "$EPISODE_DIR/result.json" \
  --goal-image "$EPISODE_DIR/full_task_goal.png"
