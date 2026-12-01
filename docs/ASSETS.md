# Robot and Scene Assets

This repository does **not** include the Stretch 3 meshes, textures, complete MuJoCo scene XML files, or YCB object assets used in the thesis experiments. Their redistribution permissions were not sufficiently verified for public release.

The environment code expects these files beneath `stretch_env/assets/`, including scene names such as:

- `simple_scene.xml`
- `simple_scene_two_objects_container.xml`

A user must obtain compatible assets from their authorized source and preserve the body, joint, actuator, camera, geom, and site names expected by `stretch_env/stretch_pick_env.py` and `stretch_env/ik/`.

Because exact assets affect contacts, inverse kinematics, camera observations, and attachment behavior, replacement assets can change experimental outcomes. The included numerical results therefore document the thesis environment but are not a guarantee that an independently reconstructed scene will be bitwise or behaviorally identical.
