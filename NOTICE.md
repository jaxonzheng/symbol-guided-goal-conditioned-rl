# Notices and Source Provenance

This notice records the provenance established during the pre-publication audit. It does not replace the license texts or constitute legal advice.

## Stabilizing Contrastive Reinforcement Learning (SCRL)

The repository is derived from Chongyi Zheng et al.'s [Stabilizing Contrastive RL](https://github.com/chongyi-zheng/stable_contrastive_rl), pinned for this audit at commit `83374b0203901d312ec74b4c9511da674958d485`. The upstream MIT notice is preserved in the root `LICENSE` file. This release does not claim authorship of the SCRL algorithm.

## TD3+BC

The upstream files under `third_party/TD3_BC/` are pinned to Scott Fujimoto's [TD3+BC](https://github.com/sfujim/TD3_BC) commit `8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f`. Its MIT license is preserved in `third_party/TD3_BC/LICENSE`. Thesis-specific goal conditioning and Stretch integration are kept under `baselines/td3_bc/`; this release does not claim authorship of the TD3+BC algorithm.

## Gymnasium-derived MuJoCo wrapper

`stretch_env/mujoco_env.py` is substantially adapted from Gymnasium's MuJoCo environment base. Gymnasium is MIT-licensed by OpenAI and the Farama Foundation. The required notice is preserved in `third_party/licenses/Gymnasium-LICENSE`.

## Development transition from SGCRL to SCRL

The thesis began from Grace Liu, Michael Tang, and Benjamin Eysenbach's
[**Single-Goal Contrastive Reinforcement Learning (SGCRL)**](https://github.com/graliuce/sgcrl) research framework.
The local SGCRL fork retains their upstream Git history. The
`gym_mujoco_test` directory did not exist in the upstream parent and was added
later in commit `78ebefb2` during the local thesis research. After the SGCRL
approach was discontinued for the thesis objectives, reusable Stretch MuJoCo
environment files were intentionally copied from that directory into the
`stable_contrastive_rl` workspace. The environment was then substantially
extended for Stabilizing Contrastive Reinforcement Learning, symbolic planning,
curriculum training, TD3+BC, and deployment. The SGCRL training framework is not
included in this release and is not a runtime dependency.

Jaxon Cheng confirms that he originally developed `stretch_pick_env.py` during
the SGCRL-based phase of the thesis. The file was not inherited from upstream
SGCRL. Identified third-party components used by the environment are attributed
separately in this notice and `stretch_env/README.md`.

`stretch_env/ik/mink_ik.py` and `stretch_env/ik/__init__.py` are adapted from
the corresponding files in Daniel Swoboda's `manipulation` package and were
carried through SGCRL into the SCRL workspace. Daniel Swoboda explicitly
authorized publication of these two adapted files under the MIT License with
proper attribution. Their scoped notice is preserved in
`third_party/licenses/MANIPULATION-IK-LICENSE`; this permission does not extend
to the rest of the `manipulation` package.

## Thesis-specific additions

Local Git history attributes the initial Stretch integration and subsequent thesis work to Jaxon Cheng. Thesis-specific work includes the PDDL/LAMA integration, four-level curriculum, geometric TD3+BC adaptation, deployment framework, dataset-generation utilities, evaluation scripts, tests, documentation, and result curation.

Jaxon Cheng confirms authorship of the thesis-specific additions and authority
to publish the thesis code, PDDL files, documentation, selected result tables,
and figures under the root MIT license. This confirmation does not alter the
licenses or authorship of inherited SCRL, TD3+BC, or other third-party code.

`stretch_pick_env.py` retains the environment developed during the SGCRL phase,
and `state_observation_wrapper.py` is a thesis-specific implementation by Jaxon
Cheng. See `stretch_env/README.md` for the file-level record.

## Third-party code inherited through SCRL

The pinned SCRL tree includes additional third-party-derived files:

| Released files | Original source | License status | Thesis-pipeline use |
|---|---|---|---|
| `rlkit/envs/pearl_envs/half_cheetah_vel.py`, `half_cheetah_dir.py` | `cbfinn/maml_rl` at `9c8e2ebd` | MIT; rllab contributors notice preserved in `third_party/licenses/MAML-RL-LICENSE` | Not imported by the audited thesis entry points |
| `rlkit/envs/pearl_envs/ant_goal.py` | `jonasrothfuss/ProMP` | MIT; notice preserved in `third_party/licenses/ProMP-LICENSE` | Not imported by the audited thesis entry points |
| `rlkit/torch/transforms/utils.py` | TorchVision `utils.py`, with optical-flow code adapted from `tomrunia/OpticalFlow_Visualization` | TorchVision BSD-3-Clause and OpticalFlow MIT notices preserved under `third_party/licenses/` | Not imported by the audited thesis entry points |

The unused RAD-derived augmentations and transform module were excluded rather
than relicensed. The release retains only SCRL's unchanged `random_crop`, which
is the sole augmentation selected by the published thesis configurations. The
public release therefore supports a narrower augmentation set than upstream
SCRL. `third_party/licenses/RAD-NOTICE` records this exclusion. The unused
TensorBoard gist logger was likewise excluded after import tracing confirmed
that no supported thesis pipeline references it.

## Excluded assets and external software

Stretch robot meshes, textures, scene XML files, and YCB object assets are intentionally excluded because redistribution rights were not established. Fast Downward/LAMA, Multiworld, MuJoCo, Mink, and the `manipulation` package remain external dependencies; only the two MIT-authorized adapted IK files described above are bundled.
