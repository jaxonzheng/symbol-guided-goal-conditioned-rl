#!/usr/bin/env bash
# B3: same B2 state-goal pairs with the hybrid C2 reward.
source "$(dirname "${BASH_SOURCE[0]}")/td3_bc_c2_b2_config.sh"
export GOAL_ACHIEVEMENT_MODE=hybrid_c2
export EXPERIMENT_LABEL=b3_five_event_cross_trajectory_hybrid_reward
