#!/usr/bin/env bash
# Train one TD3+BC curriculum stage on the trajectories used by SCRL.
#SBATCH --job-name=td3bc_curr
#SBATCH --partition=rleap_gpu_48gb
#SBATCH --account=rleap
#SBATCH --qos=rleap_deadline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm_logs/td3bc_curr_%j.out
#SBATCH --error=slurm_logs/td3bc_curr_%j.err

set -euo pipefail

: "${TD3BC_CURRICULUM_STAGE:?Set TD3BC_CURRICULUM_STAGE to 1 or 2}"
if [[ "$TD3BC_CURRICULUM_STAGE" != "1" && "$TD3BC_CURRICULUM_STAGE" != "2" ]]; then
  echo "TD3BC_CURRICULUM_STAGE must be 1 or 2" >&2
  exit 2
fi

REPO_DIR="${PROJECT_ROOT}"
VENV_DIR="${VIRTUAL_ENV}"
MAX_TIMESTEPS="${MAX_TIMESTEPS:-1000000}"
EVAL_FREQ="${EVAL_FREQ:-10000}"
EVAL_EPISODES="${EVAL_EPISODES:-25}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_GROUP="${WANDB_GROUP:-td3_bc_c1_alpha_ablation}"
TD3BC_ALPHA="${TD3BC_ALPHA:-2.5}"
TD3BC_ACTOR_OBJECTIVE="${TD3BC_ACTOR_OBJECTIVE:-td3_bc}"
FUTURE_GOAL_SAMPLING="${FUTURE_GOAL_SAMPLING:-dynamic}"
GOAL_ACHIEVEMENT_MODE="${GOAL_ACHIEVEMENT_MODE:-full_geometric}"
OBJECT_GOAL_POSITION_THRESHOLD="${OBJECT_GOAL_POSITION_THRESHOLD:-0.03}"
TARGET_OBJECT_INDEX="${TARGET_OBJECT_INDEX:-0}"
EVENT_FOCUS_PROBABILITY="${EVENT_FOCUS_PROBABILITY:-0.0}"
EVENT_DISPLACEMENT_THRESHOLD="${EVENT_DISPLACEMENT_THRESHOLD:-0.02}"
EVENT_LIFT_HEIGHT_THRESHOLD="${EVENT_LIFT_HEIGHT_THRESHOLD:-0.85}"
CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY="${CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY:-0.0}"
EVENT_SAMPLING_MODE="${EVENT_SAMPLING_MODE:-legacy_three_event}"
EVENT_DISPLACEMENT_WEIGHT="${EVENT_DISPLACEMENT_WEIGHT:-1.0}"
EVENT_ATTACHMENT_WEIGHT="${EVENT_ATTACHMENT_WEIGHT:-1.0}"
EVENT_LIFT_WEIGHT="${EVENT_LIFT_WEIGHT:-1.0}"
EVENT_RELEASE_WEIGHT="${EVENT_RELEASE_WEIGHT:-1.0}"
EVENT_PLACEMENT_WEIGHT="${EVENT_PLACEMENT_WEIGHT:-1.0}"
EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-${TD3BC_ACTOR_OBJECTIVE}_alpha${TD3BC_ALPHA}}"

if [[ "$FUTURE_GOAL_SAMPLING" != "dynamic" && "$FUTURE_GOAL_SAMPLING" != "fixed" ]]; then
  echo "FUTURE_GOAL_SAMPLING must be dynamic or fixed" >&2
  exit 2
fi

if [[ "$GOAL_ACHIEVEMENT_MODE" != "full_geometric" && "$GOAL_ACHIEVEMENT_MODE" != "object_centric" && "$GOAL_ACHIEVEMENT_MODE" != "hybrid_c2" ]]; then
  echo "GOAL_ACHIEVEMENT_MODE must be full_geometric, object_centric, or hybrid_c2" >&2
  exit 2
fi

if [[ "$EVENT_SAMPLING_MODE" != "legacy_three_event" && "$EVENT_SAMPLING_MODE" != "five_event" ]]; then
  echo "EVENT_SAMPLING_MODE must be legacy_three_event or five_event" >&2
  exit 2
fi

case "$TD3BC_ACTOR_OBJECTIVE" in
  td3_bc)
    if [[ "$TD3BC_ALPHA" != "0.1" && "$TD3BC_ALPHA" != "0.5" && "$TD3BC_ALPHA" != "1.0" && "$TD3BC_ALPHA" != "2.5" ]]; then
      echo "TD3BC alpha must be one of 0.1, 0.5, 1.0, or 2.5" >&2
      exit 2
    fi
    ;;
  pure_bc)
    if [[ "$TD3BC_ALPHA" != "0" && "$TD3BC_ALPHA" != "0.0" ]]; then
      echo "Pure BC requires TD3BC_ALPHA=0.0 to keep run metadata unambiguous" >&2
      exit 2
    fi
    ;;
  *)
    echo "TD3BC_ACTOR_OBJECTIVE must be td3_bc or pure_bc" >&2
    exit 2
    ;;
esac

if [[ "$TD3BC_CURRICULUM_STAGE" == "1" ]]; then
  SOURCE_SCRL_JOB="4493149"
  DEFAULT_DATASET="$REPO_DIR/json_trajectories/sequence_pick_place/sequence_pick_place_curriculum1_lama_4000trajs.json"
  EVAL_GOALS="$REPO_DIR/data/sequence_pick_place_eval_goals/sequence_pick_place_curriculum1_lama_500eval_goals.pkl"
  PROBLEM="$REPO_DIR/pddl_file/curriculum_training_problem-1.pddl"
  TASK_STAGE="pick_grasp"
  EVAL_HORIZON=300
else
  SOURCE_SCRL_JOB="4558536"
  DEFAULT_DATASET="$REPO_DIR/json_trajectories/sequence_pick_place/sequence_pick_place_curriculum2_lama_4000trajs.json"
  EVAL_GOALS="$REPO_DIR/data/sequence_pick_place_eval_goals/sequence_pick_place_curriculum2_lama_500eval_goals.pkl"
  PROBLEM="${CURRICULUM_PROBLEM_FILE:-$REPO_DIR/pddl_file/curriculum_training_problem-2.pddl}"
  TASK_STAGE="sequence_pick_place"
  EVAL_HORIZON=1200
  : "${PRETRAINED_MODEL:?Curriculum 2 requires PRETRAINED_MODEL}"
  : "${NORMALIZATION_PATH:?Curriculum 2 requires NORMALIZATION_PATH}"
fi

comparison_problem_args=()
if [[ -n "${COMPARISON_CURRICULUM_PROBLEM_FILE:-}" ]]; then
  comparison_problem_args+=(
    --comparison-curriculum-problem-file "$COMPARISON_CURRICULUM_PROBLEM_FILE"
  )
fi

DATASET="${DATASET:-$DEFAULT_DATASET}"
DATASET_FORMAT="${DATASET_FORMAT:-auto}"
PHYSICAL_EXPECTED_TRANSITIONS="${PHYSICAL_EXPECTED_TRANSITIONS:-}"

for required in "$DATASET" "$EVAL_GOALS" "$PROBLEM"; do
  test -e "$required"
done

LOG_DIR="$REPO_DIR/sbatch/slurm_train_logs/td3_bc_curriculum${TD3BC_CURRICULUM_STAGE}/$SLURM_JOB_ID"
mkdir -p "$LOG_DIR"
exec >"$LOG_DIR/train_${SLURM_JOB_ID}.out" 2>"$LOG_DIR/train_${SLURM_JOB_ID}.err"

source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate "$VENV_DIR"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB__SERVICE_WAIT=300

cd "$REPO_DIR"

warm_start_args=()
if [[ "$TD3BC_CURRICULUM_STAGE" == "2" ]]; then
  warm_start_args+=(
    --pretrained-model "$PRETRAINED_MODEL"
    --normalization-path "$NORMALIZATION_PATH"
  )
fi

physical_dataset_args=()
if [[ -n "$PHYSICAL_EXPECTED_TRANSITIONS" ]]; then
  physical_dataset_args+=(
    --physical-expected-transitions "$PHYSICAL_EXPECTED_TRANSITIONS"
  )
fi

python experiments/train_td3_bc.py \
  --dataset "$DATASET" \
  --dataset-format "$DATASET_FORMAT" \
  --scene-xml simple_scene_two_objects_container.xml \
  --num-objects 2 \
  --object-ids 0,1 \
  --max-timesteps "$MAX_TIMESTEPS" \
  --batch-size 256 \
  --seed 0 \
  --future-goal-sampling "$FUTURE_GOAL_SAMPLING" \
  --goal-achievement-mode "$GOAL_ACHIEVEMENT_MODE" \
  --object-goal-position-threshold "$OBJECT_GOAL_POSITION_THRESHOLD" \
  --target-object-index "$TARGET_OBJECT_INDEX" \
  --event-focus-probability "$EVENT_FOCUS_PROBABILITY" \
  --event-displacement-threshold "$EVENT_DISPLACEMENT_THRESHOLD" \
  --event-lift-height-threshold "$EVENT_LIFT_HEIGHT_THRESHOLD" \
  --cross-trajectory-final-goal-probability "$CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY" \
  --event-sampling-mode "$EVENT_SAMPLING_MODE" \
  --event-displacement-weight "$EVENT_DISPLACEMENT_WEIGHT" \
  --event-attachment-weight "$EVENT_ATTACHMENT_WEIGHT" \
  --event-lift-weight "$EVENT_LIFT_WEIGHT" \
  --event-release-weight "$EVENT_RELEASE_WEIGHT" \
  --event-placement-weight "$EVENT_PLACEMENT_WEIGHT" \
  --alpha "$TD3BC_ALPHA" \
  --actor-objective "$TD3BC_ACTOR_OBJECTIVE" \
  --terminal-mode episode_end \
  --curriculum-stage "$TD3BC_CURRICULUM_STAGE" \
  --curriculum-problem-file "$PROBLEM" \
  "${comparison_problem_args[@]}" \
  --task-stage "$TASK_STAGE" \
  --eval-goals "$EVAL_GOALS" \
  --eval-episodes "$EVAL_EPISODES" \
  --eval-freq "$EVAL_FREQ" \
  --eval-max-path-length "$EVAL_HORIZON" \
  --eval-seed 0 \
  --output-dir "$LOG_DIR/model" \
  --wandb \
  --wandb-project stretch_td3_bc \
  --wandb-group "$WANDB_GROUP" \
  --wandb-name "${SLURM_JOB_ID}_${EXPERIMENT_LABEL}" \
  --wandb-mode "$WANDB_MODE" \
  --wandb-log-interval 100 \
  "${physical_dataset_args[@]}" \
  "${warm_start_args[@]}"

cat >"$LOG_DIR/run_source.json" <<EOF
{
  "curriculum_stage": $TD3BC_CURRICULUM_STAGE,
  "source_scrl_job": "$SOURCE_SCRL_JOB",
  "curriculum_problem_file": "$PROBLEM",
  "comparison_curriculum_problem_file": "${COMPARISON_CURRICULUM_PROBLEM_FILE:-}",
  "dataset": "$DATASET",
  "dataset_format": "$DATASET_FORMAT",
  "physical_expected_transitions": "${PHYSICAL_EXPECTED_TRANSITIONS}",
  "evaluation_episodes": $EVAL_EPISODES,
  "evaluation_horizon": $EVAL_HORIZON,
  "wandb_group": "$WANDB_GROUP",
  "actor_objective": "$TD3BC_ACTOR_OBJECTIVE",
  "future_goal_sampling": "$FUTURE_GOAL_SAMPLING",
  "goal_achievement_mode": "$GOAL_ACHIEVEMENT_MODE",
  "object_goal_position_threshold_m": $OBJECT_GOAL_POSITION_THRESHOLD,
  "target_object_index": $TARGET_OBJECT_INDEX,
  "event_focus_probability": $EVENT_FOCUS_PROBABILITY,
  "event_displacement_threshold_m": $EVENT_DISPLACEMENT_THRESHOLD,
  "event_lift_height_threshold_m": $EVENT_LIFT_HEIGHT_THRESHOLD,
  "cross_trajectory_final_goal_probability": $CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY,
  "event_sampling_mode": "$EVENT_SAMPLING_MODE",
  "event_category_weights": {
    "displacement": $EVENT_DISPLACEMENT_WEIGHT,
    "attachment": $EVENT_ATTACHMENT_WEIGHT,
    "lift": $EVENT_LIFT_WEIGHT,
    "release": $EVENT_RELEASE_WEIGHT,
    "placement": $EVENT_PLACEMENT_WEIGHT
  },
  "alpha": $TD3BC_ALPHA,
  "experiment_label": "$EXPERIMENT_LABEL"
}
EOF
