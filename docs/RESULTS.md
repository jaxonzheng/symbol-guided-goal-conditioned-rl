# Curated Results

## Final 100-episode deployment

| Configuration and metric scope | Object0 grasp | Object0 placement | Object1 grasp | Object1 placement | Full task |
|---|---:|---:|---:|---:|---:|
| SCRL + LAMA, target-relative | 81/100 | 78/100 | 0/100 | 0/100 | 0/100 |
| TD3+BC + LAMA, target-relative | 2/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| Flat SCRL, continuous identity metric | 60/100 | 1/100 | 6/100 | 0/100 | 0/100 |

These are episode-level ever-achieved physical event rates. Planner metrics are target-relative within the active symbolic primitive, whereas Flat SCRL monitors both object identities continuously. The planner logs additionally confirm one wrong-object attachment of object1 for TD3+BC, giving a conservative identity-based object1-grasp lower bound of 1/100; it is not counted by the target-relative row. No controller completed the full two-object task. See `results/evaluation/deployment/METRIC_RECONCILIATION.md` before making identity-based comparisons.

## Four-level SCRL curriculum

The historical 25-episode checkpoint-selection evaluations recorded peaks of 32% for C1, 64% for C2, 8% for C3, and 4% for C4. Available 100-episode reevaluations yielded 9% for C1, 50% for C2, and 0% for C3. A comparable C4 100-episode reevaluation is unavailable.

## TD3+BC

The selected C1 goal-conditioned TD3+BC run (`4899189`) reached 24% in its 25-episode checkpoint-selection evaluation and 13% over 100 episodes. The selected C2 run (`4926714`, B3) reached 16% in its 25-episode P1 evaluation; its 100-episode reevaluation yielded 7% under P1 and 11% under historical P0.

## Diagnostic manipulation stages

The compact diagnostic summaries preserve the original run-level endpoint metrics and distinguish peak from final performance. Important caveat: run `2881939`, sometimes labeled as a 54% RGB Pick Stage 1 result, used 224x224 depth observations. Its endpoint peak was 58% and final value 54%; it is not evidence for 48x48 RGB performance.

## Provenance

Each public result directory contains structured metrics and a sanitized configuration or metadata record where one was available. `provenance/source.json` records the source revision context; `provenance/datasets.json` and `provenance/checkpoints.json` identify external artifacts.
