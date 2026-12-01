# Attribution and Licensing

## Stabilizing Contrastive Reinforcement Learning (SCRL) / RLKit

The repository originated from [Stabilizing Contrastive RL](https://github.com/chongyi-zheng/stable_contrastive_rl) at pinned base commit `83374b0203901d312ec74b4c9511da674958d485` and retains its MIT license in the root `LICENSE`. Project-specific Stretch extensions, PDDL, curriculum, TD3+BC integration, deployment, evaluation, and analysis additions are layered on that codebase. This release does not claim authorship of the underlying SCRL algorithm.

The associated paper is *Stabilizing Contrastive RL: Techniques for Offline Goal Reaching* (Zheng et al., 2023, arXiv:2306.03346). Public use should cite both the paper and upstream repository.

## TD3+BC

`third_party/TD3_BC/` contains files copied unchanged from Scott Fujimoto's TD3+BC repository at commit `8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f`. Its MIT license and upstream record are preserved in that directory. Stretch-specific adaptation lives under `baselines/td3_bc/`.

The adaptation composes the upstream actor, critic, and update implementation
with thesis-specific geometric state/goal construction, datasets, reward and
terminal signals, logging, and deployment. It does not claim authorship of the
TD3+BC algorithm.

## Gymnasium

`stretch_env/mujoco_env.py` is substantially adapted from Gymnasium's MuJoCo environment base. The OpenAI/Farama Foundation MIT notice is preserved in `third_party/licenses/Gymnasium-LICENSE`.

## SGCRL-to-SCRL development history

The thesis initially used Grace Liu, Michael Tang, and Benjamin Eysenbach's
[**Single-Goal Contrastive Reinforcement Learning (SGCRL)**](https://github.com/graliuce/sgcrl) research framework,
described in [*A Single Goal is All You Need: Skills and Exploration Emerge from
Contrastive RL without Rewards, Demonstrations, or Subgoals*](https://openreview.net/forum?id=xCkgX4Xfu0). The local fork
retains that upstream history, but the Stretch `gym_mujoco_test` directory was
added later in commit `78ebefb2` and was not present in its upstream parent.

When development moved to Stabilizing Contrastive Reinforcement Learning, the
Stretch MuJoCo environment developed during the local SGCRL phase was
intentionally copied into this workspace so that it could evolve independently.
This repository contains the resulting SCRL-based thesis implementation, not
the SGCRL training framework, and does not import SGCRL at runtime. The upstream
SGCRL algorithm files are not redistributed here.

The current `stretch_pick_env.py` retains that earlier environment as its base
but contains extensive thesis-specific changes. Local Git history proves when
the file was introduced into the local SGCRL fork and by which committer; it
does not prove the original authorship of every line before that commit. No
copyright or source header was present in the earliest surviving version.

## Manipulation IK adapter

`stretch_env/ik/mink_ik.py` is derived from the `MinkIK` implementation shipped
in `manipulation==0.1.0`, with a Stretch site-name change and a small signature
change. The package metadata identifies Daniel Swoboda and the Chair of Machine
Learning and Reasoning (i6), RWTH Aachen University, as author. Daniel Swoboda
explicitly approved MIT redistribution of `stretch_env/ik/mink_ik.py` and
`stretch_env/ik/__init__.py` with attribution. The corresponding notice is in
`third_party/licenses/MANIPULATION-IK-LICENSE`. This authorization is scoped to
those two adapted files and does not license the complete manipulation package.

## Fast Downward / LAMA

Fast Downward and LAMA are external planner dependencies and are not redistributed here. Users must install them separately and comply with their licenses.

## Robot and object assets

Stretch and YCB meshes, textures, and scene assets are excluded pending redistribution review. See `docs/ASSETS.md`.

The file-level provenance of `stretch_env/` is documented in
`stretch_env/README.md` and `NOTICE.md`. Jaxon Cheng confirms that he developed
the original `stretch_pick_env.py` during the SGCRL-based thesis phase and
authored `state_observation_wrapper.py`. He also confirms authority to publish
the thesis-specific work. Identified third-party components retain their own
attribution and license terms.

## Thesis figures

The five SVG files under `docs/figures/` are original thesis figures supplied
by Jaxon Cheng and copied unchanged from the research workspace for README
presentation. They depict the MuJoCo environment, online symbolic deployment,
offline demonstration generation and training, stage-wise deployment success,
and replanning and recovery outcomes. Jaxon Cheng has confirmed authorship and
public-release rights for these figures. Their file-level checksums and source
paths are recorded in `provenance/CODE_ATTRIBUTION.csv` and the whole-release
manifests.

## File-level record

[`../provenance/CODE_ATTRIBUTION.csv`](../provenance/CODE_ATTRIBUTION.csv)
provides the authoritative release-file classification. It records exact
upstream commits and paths, byte-identity evidence, modification summaries,
and verification status. Several files inherited through SCRL
contain their own RAD, MAML-RL, ProMP, or visualization provenance
comments. Those relationships are retained and marked for source-specific
license/notice verification rather than being represented as thesis-authored.

### Inherited third-party licensing outcome

- The MAML-RL-derived half-cheetah environments are covered by the upstream
  rllab MIT license; the notice is preserved in
  `third_party/licenses/MAML-RL-LICENSE`.
- The ProMP-derived ant task structure is MIT-licensed; the notice is preserved
  in `third_party/licenses/ProMP-LICENSE`.
- `rlkit/torch/transforms/utils.py` is derived primarily from TorchVision,
  with an OpticalFlow_Visualization-derived section. Their BSD-3-Clause and
  MIT notices are preserved under `third_party/licenses/`.
- The unused TensorBoard gist logger was excluded after repository-wide import
  tracing found no supported thesis training, evaluation, or deployment
  dependency.
- The public RAD repository supplies neither a repository license nor
  file-level license notices. The RAD-derived augmentation alternatives and
  `rlkit/networks/transform_layer.py` were therefore excluded from this release.
- The retained `random_crop` implementation differs from RAD and first appears
  in pinned SCRL history in commit
  `8e1cd26c51d990b26a6c7f762b6d148128dbf319` by Chongyi Zheng. It is preserved
  unchanged because all audited thesis training configurations use
  `augment_order=['crop']` with probability `0.5`.
- The public release intentionally supports only `crop`; unsupported upstream
  augmentation names raise an explicit error. Historical experimental results
  were produced in the original research workspace, not regenerated from the
  cleaned release tree.
