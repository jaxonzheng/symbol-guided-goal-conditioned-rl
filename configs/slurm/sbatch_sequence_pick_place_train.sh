#!/bin/bash
#SBATCH --job-name=seq_pp_train
#SBATCH --partition=rleap_gpu_48gb
#SBATCH --account=rleap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_logs/sequence_pick_place_train_%j.out
#SBATCH --error=slurm_logs/sequence_pick_place_train_%j.err

set -euo pipefail

source "${PIPELINE_CONFIG:-${PROJECT_ROOT}/configs/slurm/sequence_pick_place_config.sh}"

BC_COEF="${BC_COEF:-1.0}"
MAX_PATH_LENGTH="${MAX_PATH_LENGTH:-300}"
NUM_EVAL_EPISODES_PER_EPOCH="${NUM_EVAL_EPISODES_PER_EPOCH:-25}"
NUM_EVAL_STEPS_PER_EPOCH=$((
  MAX_PATH_LENGTH * NUM_EVAL_EPISODES_PER_EPOCH
))

cd "$REPO_DIR"
LOG_DIR="$TRAIN_LOG_ROOT/$SLURM_JOB_ID"
mkdir -p "$LOG_DIR" "$TRAIN_LOG_ROOT" slurm_logs
exec >"$LOG_DIR/train_eval_${SLURM_JOB_ID}.out" 2>"$LOG_DIR/train_eval_${SLURM_JOB_ID}.err"

source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONPATH="$PYTHONPATH:${MULTIWORLD_ROOT}"
export PYTHONPATH="$PYTHONPATH:${BULLET_MANIPULATION_ROOT}"
export PYTHONPATH="$PYTHONPATH:${BULLET_OBJECTS_ROOT}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=online

echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Stage: train"
echo "Start: $(date)"
echo "Demo PKL: $OUTPUT_PKL"
echo "Eval goals: $EVAL_GOALS"
echo "Actor objective lambda (bc_coef): $BC_COEF"
echo "QF representation normalization: ${QF_REPR_NORM:-default}"
echo "Training epochs: ${TRAIN_START_EPOCH:-0} to $(( ${TRAIN_NUM_EPOCHS:-300} - 1 ))"
echo "Evaluation: $NUM_EVAL_EPISODES_PER_EPOCH episodes x $MAX_PATH_LENGTH steps = $NUM_EVAL_STEPS_PER_EPOCH steps/epoch"

curriculum_args=()
if [ -n "${CURRICULUM_PROBLEM_FILE:-}" ]; then
  curriculum_problem_file="$CURRICULUM_PROBLEM_FILE"
  if [[ "$curriculum_problem_file" != /* ]]; then
    curriculum_problem_file="$REPO_DIR/$curriculum_problem_file"
  fi
  curriculum_args+=(
    --arg_binding="env_kwargs.curriculum_problem_file=$curriculum_problem_file"
    --arg_binding="env_kwargs.target_obj_id=${CURRICULUM_TARGET_OBJ_ID:-0}"
    --arg_binding="algo_kwargs.best_checkpoint_metric=eval/state_desired_goal/final/curriculum_goal_success Mean"
    --arg_binding="algo_kwargs.best_checkpoint_mode=max"
  )
  echo "Curriculum problem: $curriculum_problem_file"
  echo "Curriculum target:  object${CURRICULUM_TARGET_OBJ_ID:-0}"
fi

pretrained_args=()
if [ -n "${PRETRAINED_RL_PATH:-}" ]; then
  pretrained_args+=(--arg_binding="pretrained_rl_path=$PRETRAINED_RL_PATH")
  echo "Pretrained checkpoint: $PRETRAINED_RL_PATH"
fi

qf_args=()
if [ -n "${QF_REPR_NORM:-}" ]; then
  qf_args+=(--arg_binding="qf_kwargs.repr_norm=$QF_REPR_NORM")
fi

python experiments/train_eval_stable_contrastive_rl.py \
  --data_dir "$REPO_DIR/data" \
  --base_log_dir "$REPO_DIR/$LOG_DIR" \
  --demo_pkl "$REPO_DIR/$OUTPUT_PKL" \
  --eval_goals "$REPO_DIR/$EVAL_GOALS" \
  --arg_binding="env_kwargs.task_stage=${ENV_TASK_STAGE:-$TASK_NAME}" \
  --arg_binding="env_kwargs.num_objects=$NUM_OBJECTS" \
  --arg_binding="env_kwargs.scene_xml=${SCENE_XML:-simple_scene.xml}" \
  --arg_binding="env_kwargs.force_pick_grasp_gripper=False" \
  --arg_binding="env_kwargs.pick_grasp_reset_to_pregrasp=False" \
  --arg_binding="env_kwargs.pick_grasp_attach_mode=contact" \
  --arg_binding="algo_kwargs.start_epoch=${TRAIN_START_EPOCH:-0}" \
  --arg_binding="algo_kwargs.num_epochs=${TRAIN_NUM_EPOCHS:-300}" \
  --arg_binding="max_path_length=$MAX_PATH_LENGTH" \
  --arg_binding="algo_kwargs.num_eval_steps_per_epoch=$NUM_EVAL_STEPS_PER_EPOCH" \
  --arg_binding="trainer_kwargs.bc_coef=$BC_COEF" \
  --arg_binding="logger_config.wandb_kwargs.group=$WANDB_GROUP" \
  --arg_binding="logger_config.wandb_kwargs.name='${SLURM_JOB_ID}_lambda${BC_COEF}'" \
  "${curriculum_args[@]}" \
  "${pretrained_args[@]}" \
  "${qf_args[@]}" \
  --local \
  --gpu

echo "End: $(date)"
