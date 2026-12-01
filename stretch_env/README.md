# Stretch Environment Provenance

The release intentionally contains environment Python code but no robot, scene,
texture, or YCB assets. The thesis initially used Grace Liu, Michael Tang, and
Benjamin Eysenbach's **Single-Goal Contrastive Reinforcement Learning (SGCRL)**
framework. A Stretch environment was added later in the local SGCRL fork; it
was not present in the upstream parent. That reusable environment was
intentionally migrated to the Stabilizing Contrastive Reinforcement Learning
workspace and then extended for the thesis. The SGCRL training framework is
neither included nor required at runtime. This table records the
strongest provenance evidence available from the original workspaces, package
metadata, and local Git history as audited on 2026-11-30.

| File | Provenance found | Classification | Publication action |
|---|---|---|---|
| `__init__.py` | Added by Jaxon Cheng in thesis commit `8d980c45` to expose the intentionally migrated environment; the SGCRL counterpart was empty. | Thesis integration glue documenting the SGCRL-to-SCRL transition. | MIT, thesis-specific contribution by Jaxon Cheng. |
| `mujoco_env.py` | Local `sgcrl` origin plus substantial similarity to Gymnasium's MuJoCo base environment. | Modified third-party Gymnasium code with local integration changes. | Gymnasium MIT notice is included under `third_party/licenses/`; retain it. |
| `stretch_pick_env.py` | The file was absent from upstream SGCRL and was originally developed by Jaxon Cheng during the local SGCRL-based thesis phase, first appearing in commit `78ebefb2`. It was intentionally migrated in thesis commit `8d980c45`; the release has since grown from 725 to 2,436 lines with extensive thesis-specific functionality. | Thesis environment developed by Jaxon Cheng, with separately attributed dependencies and adapted components. | MIT, thesis-specific contribution by Jaxon Cheng. |
| `ik/mink_ik.py` | The SGCRL and thesis copies are byte-identical. Comparison with the installed `manipulation==0.1.0` package shows that this is its `MinkIK` implementation with a Stretch frame-name change and a small signature change. | Adapted `manipulation` code carried through SGCRL into SCRL; original implementation attributed to Daniel Swoboda. | Daniel Swoboda approved MIT redistribution with attribution; retain `third_party/licenses/MANIPULATION-IK-LICENSE`. |
| `ik/__init__.py` | Adapted from `manipulation==0.1.0` to import the local `mink_ik.py`, then carried through SGCRL into the thesis workspace. | Adapted integration glue attributed to Daniel Swoboda's manipulation package. | Covered by the same scoped MIT authorization and notice; no broader manipulation-package permission is implied. |
| `image_observation_wrapper.py` | Added in thesis commit `8d980c45` and subsequently modified for the thesis. | Thesis-specific SCRL observation integration. | MIT, thesis-specific contribution by Jaxon Cheng. |
| `state_observation_wrapper.py` | Present as an untracked source file in the audited research workspace; Jaxon Cheng explicitly confirms authorship. | Thesis-specific geometric observation integration. | MIT, thesis-specific contribution by Jaxon Cheng. |

## External dependencies

The code imports Gymnasium, MuJoCo, Mink, and `manipulation`. Those packages
remain external dependencies governed by their own licenses. The exception is
the adapted `MinkIK` implementation explicitly documented above; the rest of
the `manipulation` package is not bundled.

## Assets

`stretch_env/assets/` is ignored and contains no released files. See `docs/ASSETS.md` for the expected scene names and reproducibility implications.
