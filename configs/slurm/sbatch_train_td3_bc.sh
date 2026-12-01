#!/bin/bash
#SBATCH --job-name=td3_bc_smoke
#SBATCH --partition=rleap_gpu_48gb
#SBATCH --account=rleap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/td3_bc_%j.out
#SBATCH --error=slurm_logs/td3_bc_%j.err

set -euo pipefail

REPO_DIR="${PROJECT_ROOT}"
VENV_DIR="${VIRTUAL_ENV}"
DATASET="${DATASET:-json_trajectories/sequence_pick_place/sequence_pick_place_2objects_scene_1trajs.json}"
MAX_TRAJECTORIES="${MAX_TRAJECTORIES:-1}"
MAX_TIMESTEPS="${MAX_TIMESTEPS:-10}"
TERMINAL_MODE="${TERMINAL_MODE:-episode_end}"
WANDB_ENABLED="${WANDB_ENABLED:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-stretch_td3_bc}"
WANDB_GROUP="${WANDB_GROUP:-td3_bc_full_sequence}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_LOG_INTERVAL="${WANDB_LOG_INTERVAL:-100}"

cd "$REPO_DIR"
LOG_DIR="$REPO_DIR/sbatch/slurm_train_logs/td3_bc/$SLURM_JOB_ID"
mkdir -p "$LOG_DIR"
exec >"$LOG_DIR/train_${SLURM_JOB_ID}.out" 2>"$LOG_DIR/train_${SLURM_JOB_ID}.err"

source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

WANDB_ARGS=()
if [[ "$WANDB_ENABLED" == "1" ]]; then
  WANDB_ARGS+=(
    --wandb
    --wandb-project "$WANDB_PROJECT"
    --wandb-group "$WANDB_GROUP"
    --wandb-mode "$WANDB_MODE"
    --wandb-log-interval "$WANDB_LOG_INTERVAL"
    --wandb-name "${SLURM_JOB_ID}_td3_bc"
  )
fi

python experiments/train_td3_bc.py \
  --dataset "$DATASET" \
  --max-trajectories "$MAX_TRAJECTORIES" \
  --max-timesteps "$MAX_TIMESTEPS" \
  --terminal-mode "$TERMINAL_MODE" \
  --output-dir "$LOG_DIR/model" \
  "${WANDB_ARGS[@]}"
