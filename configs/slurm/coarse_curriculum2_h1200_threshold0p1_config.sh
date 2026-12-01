#!/bin/bash
# Curriculum 2 warm-started from run 4493149 with a 4x horizon.
CURRICULUM_STAGE=2
CURRICULUM_TARGET_OBJ_ID=0
CURRICULUM_THRESHOLD=0.1
CURRICULUM_RUN_SUFFIX="_h1200_threshold0p1"
MAX_PATH_LENGTH=1200
PRETRAINED_RL_PATH="${PRETRAINED_RL_PATH:-${PROJECT_ROOT}/sbatch/slurm_train_logs/sequence_pick_place_curriculum1_lama_threshold0p1/4493149/experiments/train_eval_stable_contrastive_rl/run0/id0/best.pt}"
source "${PROJECT_ROOT}/configs/slurm/coarse_curriculum_common.sh"
