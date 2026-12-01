#!/bin/bash
# New C1 planner candidates used only to fill the exact-109 physical dataset.
CURRICULUM_STAGE=1
CURRICULUM_TARGET_OBJ_ID=0
CURRICULUM_RUN_SUFFIX="_physical_supplement_v1"
DATA_ARTIFACT_SUFFIX="_physical_supplement_v1"
source "${PROJECT_ROOT}/configs/slurm/coarse_curriculum_common.sh"

NUM_SEQUENCE_CANDIDATES=12000
TARGET_SEQUENCE_TRAJECTORIES=1200
DATA_ARTIFACT_PREFIX="sequence_pick_place_curriculum1_lama_physical_supplement_v1"
SAMPLE_JSON="json_samples/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_${NUM_SEQUENCE_CANDIDATES}samples.json"
TRAJECTORY_JSON="json_trajectories/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_${TARGET_SEQUENCE_TRAJECTORIES}trajs.json"
LAMA_PLAN_FILE="json_samples/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_lama.sas_plan"
