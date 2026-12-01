# Installation

## Tested environment

The thesis experiments used Linux, Python 3.9.23, PyTorch 2.1.2, MuJoCo 3.1.6, Gym 0.26.2, and Gymnasium 1.1.1. `environment.yml` and `requirements.txt` record the verified core package versions.

```bash
conda env create -f environment.yml
conda activate symbol-guided-gcrl
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

The bundled RLKit tree contains historical integrations for packages such as D4RL, Multiworld, RoboVerse, Ray, and TensorFlow. Most legacy backends are not needed for the Stretch experiments; however, the surviving SCRL training path still imports Multiworld interfaces, as documented below.

## External requirements

1. Install Fast Downward and make its executable available through `FAST_DOWNWARD_ROOT` or `--planner-cmd`.
2. Place the approved Stretch robot, scene XML, mesh, texture, and YCB assets under `stretch_env/assets/` as documented in `docs/ASSETS.md`.
3. Obtain demonstration datasets and checkpoints listed in `provenance/datasets.json` and `provenance/checkpoints.json`.
4. Use a system with MuJoCo-compatible OpenGL rendering. Headless jobs may require EGL, for example `MUJOCO_GL=egl`.

## Validation

```bash
python -m compileall -q rlkit baselines pddl_modules pddl_scripts scripts stretch_env
pytest -q tests/test_pddl_exclusive_effects.py
```

Tests that instantiate MuJoCo scenes will fail until the external assets are installed. GPU training additionally requires a CUDA-compatible PyTorch build matching the target cluster.

## Historical SCRL dependency

The SCRL training stack imports [`multiworld`](https://github.com/vitchyr/multiworld) through RLKit's contextual environment wrappers. It was supplied externally in the thesis setup and is not bundled or pinned by the surviving environment metadata. Install a compatible upstream checkout and add it to `PYTHONPATH` before SCRL training. TD3+BC, PDDL parsing, deployment-controller, and result-analysis components do not require it.

`requirements-thesis-lock.txt` records the exact verified package versions, including the cluster-specific `torch==2.1.2.post304` build. `requirements.txt` substitutes the public `torch==2.1.2` release for portability. Use `requirements-dev.txt` to add the test runner.
