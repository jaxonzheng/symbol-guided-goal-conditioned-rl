#!/usr/bin/env python3
"""
Visualize sampled continuous states in MuJoCo simulator.

Loads sampled state pairs and renders them in 3D using StretchPickEnv.
Saves renders to disk as PNG images.
"""

import sys
import json
from pathlib import Path
import numpy as np

repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))


def render_state_in_mujoco(env, continuous_state: dict, label: str = "State", output_dir: Path = None):
    """
    Set MuJoCo environment to a continuous state and render.
    """
    import mujoco
    
    print(f"\n  Setting {label}...")
    print(f"    Object position: ({continuous_state['object0_pos'][0]:.3f}, {continuous_state['object0_pos'][1]:.3f}, {continuous_state['object0_pos'][2]:.3f})")
    print(f"    Target gripper position: ({continuous_state['ee_pos'][0]:.3f}, {continuous_state['ee_pos'][1]:.3f}, {continuous_state['ee_pos'][2]:.3f})")
    
    # Set object position via qpos (follow stretch_pick_env pattern)
    obj_qpos_start = 21  # IDX_OBJ_X
    obj_pos = continuous_state['object0_pos']
    env.data.qpos[obj_qpos_start:obj_qpos_start+3] = obj_pos
    env.data.qpos[obj_qpos_start+3:obj_qpos_start+7] = [1, 0, 0, 0]  # Identity quaternion
    
    # Set gripper position via IK (same as stretch_pick_env._compute_goal_with_ik)
    ee_pos_target = continuous_state['ee_pos']
    
    try:
        # Set mocap target to the desired EE position
        mocap_id = int(env.model.body_mocapid[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "target0")
        ])
        
        env.data.mocap_pos[mocap_id] = np.array(ee_pos_target)
        env.data.mocap_quat[mocap_id] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(env.model, env.data)
        
        # Update IK and solve
        env.ik.update_configuration(env.data.qpos)
        success = env.ik.converge_ik(dt=0.01)
        
        # Apply solution
        env.data.qpos[:] = env.ik.configuration.q
        mujoco.mj_forward(env.model, env.data)
        
        # Get actual gripper position after IK
        ee_site_id = env.model.site("ee_site").id
        actual_ee_pos = env.data.site_xpos[ee_site_id].copy()
        
        dx = actual_ee_pos[0] - obj_pos[0]
        dy = actual_ee_pos[1] - obj_pos[1]
        dz = actual_ee_pos[2] - obj_pos[2]
        dist = np.sqrt(dx**2 + dy**2 + dz**2)
        
        print(f"    Actual gripper position:  ({actual_ee_pos[0]:.3f}, {actual_ee_pos[1]:.3f}, {actual_ee_pos[2]:.3f})")
        print(f"    Distance to object: {dist:.4f}m (dx={dx:.4f}, dy={dy:.4f}, dz={dz:.4f})")
        print(f"    ✓ Gripper positioned (IK {'converged' if success else 'best-effort'})")
        
    except Exception as e:
        print(f"    ⚠ IK positioning failed: {e}")
        mujoco.mj_forward(env.model, env.data)
    
    # Render
    try:
        # Debug: print camera info before render
        print(f"    📷 Using camera: {env.camera_name} (id={env.camera_id})")
        
        frame = env.render()
        if frame is not None:
            print(f"    ✓ Rendered ({frame.shape[0]}x{frame.shape[1]} pixels)")
            
            # Save frame if output_dir provided
            if output_dir is not None:
                from PIL import Image
                output_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{label.replace(' ', '_').lower()}.png"
                filepath = output_dir / filename
                img = Image.fromarray(frame)
                img.save(filepath)
                print(f"    💾 Saved to {filepath.name}")
            
            return frame
        else:
            print(f"    ✗ Render returned None")
            return None
    except Exception as e:
        print(f"    ✗ Render failed: {e}")
        return None


def main(json_file: str = None):
    """
    Load sampled states and visualize in MuJoCo.
    
    Args:
        json_file: Path to JSON file (default: latest sampled_states_*.json)
    """
    print("=" * 70)
    print("Visualize Sampled States in MuJoCo")
    print("=" * 70)
    
    # =========================================================================
    # Find JSON file
    # =========================================================================
    if json_file is None:
        viz_dir = repo_root / "visualizations"
        json_files = sorted(viz_dir.glob("sampled_states_*.json"), reverse=True)
        
        if not json_files:
            print("ERROR: No sampled_states_*.json files found in visualizations/")
            return
        
        json_file = json_files[0]
        print(f"Found latest: {json_file.name}\n")
    else:
        json_file = Path(json_file)
    
    if not json_file.exists():
        print(f"ERROR: File not found: {json_file}")
        return
    
    # =========================================================================
    # Load JSON
    # =========================================================================
    print("[Step 1] Load sampled states from JSON")
    print("─" * 70)
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    action_name = data['action']
    num_samples = data['num_samples']
    samples = data['samples']
    
    print(f"Action: {action_name}")
    print(f"Num samples: {num_samples}\n")
    
    # =========================================================================
    # Initialize MuJoCo environment
    # =========================================================================
    print("[Step 2] Initialize MuJoCo environment")
    print("─" * 70)
    
    try:
        from stretch_env.stretch_pick_env import StretchPickEnv
    except ImportError as e:
        print(f"ERROR: Could not import StretchPickEnv: {e}")
        print("Make sure gymnasium and mujoco are installed.")
        return
    
    try:
        print("Creating StretchPickEnv with render_mode='rgb_array'...")
        # Use left_front_view camera for better depth perception
        env = StretchPickEnv(num_objects=1, render_mode="rgb_array", camera_name="left_front_view")
        print(f"  camera_name set to: {env.camera_name}")
        
        obs_result = env.reset()
        print("✓ Environment initialized with left_front_view camera\n")
    except Exception as e:
        print(f"ERROR: Could not initialize environment: {e}")
        return
    
    # =========================================================================
    # Render each sample
    # =========================================================================
    print("[Step 3] Render samples in MuJoCo")
    print("─" * 70)
    
    # Create output directory for renders
    render_output_dir = repo_root / "visualizations" / f"renders_{action_name}"
    
    for i, sample in enumerate(samples, 1):
        initial_state = sample['initial_state']
        goal_state = sample['goal_state']
        
        print(f"\n──── Sample {i}/{num_samples} ────")
        sample_dir = render_output_dir / f"sample_{i}"
        
        # Render initial state
        initial_frame = render_state_in_mujoco(env, initial_state, "INITIAL STATE", sample_dir)
        
        # Render goal state
        goal_frame = render_state_in_mujoco(env, goal_state, "GOAL STATE", sample_dir)
    
    # =========================================================================
    # Summary
    # =========================================================================
    env.close()
    
    print(f"\n{'='*70}")
    print(f"✓ Visualized {num_samples} sample(s) in MuJoCo")
    print(f"📁 Renders saved to: {render_output_dir}")
    print("="*70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize sampled states in MuJoCo")
    parser.add_argument("--file", type=str, default=None,
                       help="Path to JSON file (default: use latest)")
    
    args = parser.parse_args()
    
    main(json_file=args.file)
