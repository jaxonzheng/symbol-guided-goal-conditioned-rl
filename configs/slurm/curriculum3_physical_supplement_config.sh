#!/bin/bash
# New C3 planner trajectories used only to fill the corrected physical dataset.
CURRICULUM_STAGE=3
CURRICULUM_TARGET_OBJ_ID=1
CURRICULUM_RUN_SUFFIX="_physical_supplement_v1"
DATA_ARTIFACT_SUFFIX="_physical_supplement_v1"
source "${PROJECT_ROOT}/configs/slurm/coarse_curriculum_common.sh"

NUM_SEQUENCE_CANDIDATES=30000
TARGET_SEQUENCE_TRAJECTORIES=2200
DATA_ARTIFACT_PREFIX="sequence_pick_place_curriculum3_lama_physical_supplement_v1"
SAMPLE_JSON="json_samples/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_${NUM_SEQUENCE_CANDIDATES}samples.json"
TRAJECTORY_JSON="json_trajectories/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_${TARGET_SEQUENCE_TRAJECTORIES}trajs.json"
LAMA_PLAN_FILE="json_samples/sequence_pick_place/${DATA_ARTIFACT_PREFIX}_lama.sas_plan"
