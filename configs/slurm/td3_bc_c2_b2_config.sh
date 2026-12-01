#!/usr/bin/env bash
# B2: five-event sampling plus cross-trajectory placement goals, original reward.
source "$(dirname "${BASH_SOURCE[0]}")/td3_bc_c2_b1_config.sh"
export GOAL_ACHIEVEMENT_MODE=object_centric
export EVENT_SAMPLING_MODE=five_event
export CROSS_TRAJECTORY_FINAL_GOAL_PROBABILITY=0.5
export EXPERIMENT_LABEL=b2_five_event_cross_trajectory_original_reward
