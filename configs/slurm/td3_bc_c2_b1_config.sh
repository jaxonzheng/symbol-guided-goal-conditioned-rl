#!/usr/bin/env bash
# B1: five-event sampling with the original 3 cm object-centric reward.
TD3BC_B_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TD3BC_CURRICULUM_STAGE=2
export DATASET="$TD3BC_B_REPO_DIR/json_trajectories/sequence_pick_place_physical_contact_release_v1_curriculum2_complete4000_supp4877117"
export DATASET_FORMAT=physical_pkl
export PHYSICAL_EXPECTED_TRANSITIONS=219
export PRETRAINED_MODEL="$TD3BC_B_REPO_DIR/sbatch/slurm_train_logs/td3_bc_curriculum1/4899189/model/best"
export NORMALIZATION_PATH="$TD3BC_B_REPO_DIR/sbatch/slurm_train_logs/td3_bc_curriculum1/4899189/model/state_normalization.npz"
export MAX_TIMESTEPS=25000
export EVAL_FREQ=5000
export EVAL_EPISODES=25
export TD3BC_ALPHA=0.1
export GOAL_ACHIEVEMENT_MODE=object_centric
export OBJECT_GOAL_POSITION_THRESHOLD=0.03
export EVENT_FOCUS_PROBABILITY=0.5
export EVENT_SAMPLING_MODE=five_event
export CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY=0.0
export CURRICULUM_PROBLEM_FILE="$TD3BC_B_REPO_DIR/pddl_file/curriculum_training_problem-2-complete.pddl"
export COMPARISON_CURRICULUM_PROBLEM_FILE="$TD3BC_B_REPO_DIR/pddl_file/curriculum_training_problem-2.pddl"
export WANDB_GROUP=td3_bc_c2_b_matrix
export EXPERIMENT_LABEL=b1_five_event_original_reward
