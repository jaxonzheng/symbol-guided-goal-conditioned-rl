# Three-controller deployment analysis

## Compact comparison

Primary entries are ever-achieved success with 95% Wilson intervals.

| Metric | SCRL + LAMA | TD3+BC + LAMA | Flat SCRL |
|---|---:|---:|---:|
| Object 0 grasp | 81/100 (81%; 72.2-87.5%) | 2/100 (2%; 0.6-7.0%) | 60/100 (60%; 50.2-69.1%) |
| Object 0 placement | 78/100 (78%; 68.9-85.0%) | 0/100 (0%; 0.0-3.7%) | 1/100 (1%; 0.2-5.4%) |
| Object 1 grasp | 0/100 (0%; 0.0-3.7%) | 0/100 (0%; 0.0-3.7%) | 6/100 (6%; 2.8-12.5%) |
| Object 1 placement | 0/100 (0%; 0.0-3.7%) | 0/100 (0%; 0.0-3.7%) | 0/100 (0%; 0.0-3.7%) |
| Full-task success | 0/100 (0%; 0.0-3.7%) | 0/100 (0%; 0.0-3.7%) | 0/100 (0%; 0.0-3.7%) |

## Verification

- Seeds: PASS; every configuration contains exactly seeds 0-99.
- Maximum horizon: PASS; all use 2,400 steps.
- Initial conditions: the planner controllers have identical initial symbolic states for every seed, and Flat SCRL starts empty-handed with neither object attached nor inside the container. Exact cross-framework pose equality cannot be proven because planner result JSONs omit initial object poses.
- Physical predicates: grasp uses persistent MuJoCo attachment; placement uses `in(object,container0)` and `handempty`; full success requires both objects inside and an empty hand.
- Logging scope limitation: Flat SCRL checks both object identities continuously, while planner diagnostics are target-relative within symbolic primitives. A wrong-object attachment can therefore be absent from a planner stage count.

## Initial plan and execution order

- Raw LAMA selected object1 first in 100/100 episodes for both controllers.
- The preferred-object helper reordered object0 first in 100/100 episodes for both controllers, and object0 was the actual first executed pick in all episodes.
- Raw initial plans matched between controllers for 100/100 seeds; reordered plans also matched for 100/100.
- SCRL target-grasp rate when object0 was attempted first: 81/100 (81%; 72.2-87.5%).
- SCRL target-grasp rate when object1 was attempted after object0: 0/78 (0%; 0.0-4.7%).
- TD3+BC target-grasp rate when object0 was attempted first: 2/100 (2%; 0.6-7.0%).
- No executed episode attempted object1 first, and TD3+BC never executed a `cluttered_pick(object1)` action; those conditional rates are undefined rather than 0%.

## Object1 histories

- SCRL reached an object1-related stage in 78 episodes. It terminated on `pick(object1)` in 72; in the other six seeds (9, 40, 50, 90, 91, 96), replanning returned to `place(object0)` and the episode ended there.
- TD3+BC seed 95 reached `place_sequence(object1)` after attaching object1 during the attempted object0 pick. The replanned symbolic state was `on-table(object0), holding(object1)`. It did not represent successful object0 placement or an intentional object1 pick.
- The observed 81/100 object0-first versus 0/78 object1-after-object0 SCRL grasp rates confound object identity, order, post-placement robot state, and goal distribution. The logs support association, not a causal attribution.

## Endpoint retention available for Flat SCRL

- Object0 grasp: 60 ever, 57 retained at the endpoint.
- Object0 placement: 1 ever, 0 retained at the endpoint.
- Object1 grasp: 6 ever, 5 retained at the endpoint.
- Object1 placement and full-task success: 0 ever and 0 at the endpoint.
- Comparable object-level endpoint fields were not stored for planner runs, so they are not inferred.

## Main interpretation

SCRL + LAMA was strongest on first-object manipulation (81% grasp and 78% placement). Flat SCRL often attached object0 (60%) but almost never converted attachment into placement (1%), while TD3+BC + LAMA attached object0 in 2% and never placed it. No configuration completed the two-object task. The hierarchy therefore substantially improved completion of the trained object0 pick-and-place sequence, but it did not solve transfer to object1.

Flat SCRL is not a separately trained monolithic controller. It reuses the C2 checkpoint with one fixed full-task goal image outside the C2 training distribution. The comparison tests direct deployment of that checkpoint against hierarchical goal decomposition, not the general value of monolithic SCRL trained for the full task.

## Failure distributions

- SCRL + LAMA terminal primitives: {'cluttered_pick_object0': 19, 'cluttered_pick_object1': 72, 'place_sequence_object0': 9}.
- TD3+BC + LAMA terminal primitives: {'cluttered_pick_object0': 98, 'place_sequence_object0': 1, 'place_sequence_object1': 1}.
- Flat SCRL outcome categories: {'grasp_without_placement': 65, 'no_physical_grasp': 34, 'one_object_placed_other_not_grasped': 1}.
- The existing terminal-attempted-primitive figure remains planner-only because Flat SCRL has no symbolic primitives.

## Figure captions

**Stage-wise comparison.** Ever-achieved physical success across 100 matched episodes per deployment configuration; error bars show 95% Wilson confidence intervals. SCRL with LAMA substantially improves object0 grasping and placement over both TD3+BC with LAMA and direct Flat SCRL deployment, but none of the configurations completes the two-object task. Flat SCRL reuses the C2 checkpoint with an out-of-distribution fixed full-task goal and is not a separately trained monolithic policy.

**Initial order.** Initial object choice in the raw LAMA plan and the plan executed after preferred-object ordering, over 100 matched episodes per planner-based controller. LAMA selected object1 first for every seed, while the execution helper deterministically reordered object0 first for both controllers; post-replanning order is not shown.

## Execution totals

- SCRL + LAMA: 100 results, mean 2318.49 steps, replans mean 2.90.
- TD3+BC + LAMA: 100 results, mean 2281.04 steps, replans mean 2.87.
- Flat SCRL: 100 results, mean 2400.00 steps, replans not applicable.
