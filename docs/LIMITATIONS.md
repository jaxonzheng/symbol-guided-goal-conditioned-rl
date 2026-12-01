# Reproducibility and Experimental Limitations

- Robot, scene, texture, and YCB assets are omitted because redistribution permission is unresolved.
- Large demonstrations and checkpoints are external; this repository alone cannot run training or deployment.
- Fast Downward/LAMA is an external dependency.
- Some historical SCRL runs did not record an explicit training seed.
- Several diagnostic peak epochs were evaluated but not saved as checkpoints.
- Selected historical C3 and C4 SCRL checkpoint files are no longer present in the audited run directories.
- The corrected physical C4 dataset was not completed; C3 artifacts require validation before reuse.
- The scratch SCRL C2 run included in the compact metrics ended at epoch 290/300 and had no explicit seed in the surviving configuration.
- Historical observation-ablation evidence is incomplete: the old 48x48 RGB run cited in notes lacks its original log, while run `2881939` is verified as 224x224 depth.
- The final planner metrics include replanning and recovery. Target-relative symbolic primitive success and named-object physical events answer different questions.
- Flat SCRL reused the C2 checkpoint with an out-of-distribution complete-task goal; it is not a separately trained monolithic baseline.
- All three final 100-episode deployment configurations achieved 0/100 full-task success.
- Exact numerical reproduction depends on the original MuJoCo assets, physics configuration, package builds, GPU kernels, and external artifacts.
- Historical experiments were run from the original research workspace. The public release removes unused RAD-derived augmentation implementations and intentionally supports only the unchanged SCRL `crop` augmentation used by the published configurations (`augment_order=['crop']`, probability `0.5`).
- Only `stretch_env/ik/mink_ik.py` and `stretch_env/ik/__init__.py` are redistributed from the manipulation package under Daniel Swoboda's scoped MIT authorization; the rest of that package remains an external dependency.
