# Upstream TD3+BC

The files `TD3_BC.py`, `utils.py`, and `LICENSE` are copied unchanged from:

- Repository: https://github.com/sfujim/TD3_BC
- Commit: `8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f`

Stretch-specific dataset, state, reward, terminal, and evaluation integration
lives under `baselines/td3_bc/`. Keeping that code separate makes the baseline's
algorithm and MLP architecture directly comparable with the official source.
