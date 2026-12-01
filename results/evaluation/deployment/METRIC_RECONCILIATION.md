# Deployment Metric Reconciliation

This audit uses only the completed per-episode JSON logs. It does not rerun simulation.

## Main finding

The planner-based stage metrics are **target-relative physical metrics**. A physical attachment is counted for object *k* only when it is observed while executing `cluttered_pick(object{k})`. They are not continuous named-object metrics.

## Wrong-object events

| Controller | Events | Episodes | Intended -> actually held | Successful recovery primitive episodes | Physical recovery placement episodes | Full-task successes |
|---|---:|---:|---|---:|---:|---:|
| SCRL + LAMA | 223 | 77 | {'object1->object0': 223} | 76 | 76 | 0 |
| TD3+BC + LAMA | 1 | 1 | {'object0->object1': 1} | 0 | 0 | 0 |

For SCRL, the wrong-object events are attempts to pick object1 that leave object0 held. They do **not** show SCRL grasping object1 while targeting object0. For TD3+BC, the one wrong-object event is the converse: object1 is held after an object0 pick attempt.

Every event is physically corroborated twice in the logs: the replanning state contains `holding(actual_object)`, and the immediately following recovery action records attachment of that same object at step 0. None of these wrong attachments is counted directly by the existing target-relative grasp metric. In the SCRL episodes, object0 had already satisfied its own target-relative grasp metric earlier in the episode.

## Recovery breakdown

SCRL generated 223 wrong-object events. LAMA selected `{'(place_sequence object0 container0)': 221, '(place object0 container0)': 2}`. Of these, 217 recovery primitives succeeded and 217 recorded the physical placement condition. In all 217 successful cases, both `in(object0,container0)` and `handempty` were satisfied. Execution then returned to `cluttered_pick(object1)` in 217 events across 76 episodes. Six recovery actions failed, and seed 91 was the only wrong-object episode with no successful recovery. Full-task success remained 0/100.

## Original versus identity-based counts

All entries are episode-level ever-observed counts out of 100. Planner identity counts are conservative lower bounds because non-target identities are not checked on every step.

| Controller and scope | O0 grasp | O0 placement | O1 grasp | O1 placement | Full task |
|---|---:|---:|---:|---:|---:|
| SCRL + LAMA, original target-relative | 81 | 78 | 0 | 0 | 0 |
| SCRL + LAMA, identity log-confirmed lower bound | 81 | 78 | 0 | 0 | 0 |
| TD3+BC + LAMA, original target-relative | 2 | 0 | 0 | 0 | 0 |
| TD3+BC + LAMA, identity log-confirmed lower bound | 2 | 0 | 1 | 0 | 0 |
| Flat SCRL, continuous identity metric | 60 | 1 | 6 | 0 | 0 |

## Interpretation

The 77 SCRL episodes with a wrong-object holding state and 76 with successful recovery are compatible with 0 object1 grasps: object0, not object1, was physically held during failed object1 pick attempts. A successful recovery means the recovery placement primitive succeeded; it does not imply object1 was grasped or that the two-object task succeeded.

The existing stage-wise figure is valid if described as target-relative success during the intended symbolic primitive. It is potentially misleading if described as continuous physical manipulation of each named object. For an identity-based three-controller comparison, the planner logs provide only lower bounds, whereas Flat SCRL provides exact per-step monitoring.
