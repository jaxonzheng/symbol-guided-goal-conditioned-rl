"""Portable local defaults for RLKit launchers.

Cluster, cloud, and container paths must be supplied through environment
variables rather than committed machine-specific paths.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[2]))
CODE_DIRS_TO_MOUNT = [str(PROJECT_ROOT)]
for env_name in ('MULTIWORLD_ROOT', 'BULLET_MANIPULATION_ROOT', 'DOODAD_ROOT'):
    value = os.environ.get(env_name)
    if value:
        CODE_DIRS_TO_MOUNT.append(value)

DIR_AND_MOUNT_POINT_MAPPINGS = []
LOCAL_LOG_DIR = os.environ.get('RLKIT_LOG_DIR', str(PROJECT_ROOT / 'logs'))
RUN_DOODAD_EXPERIMENT_SCRIPT_PATH = os.environ.get(
    'DOODAD_RUN_SCRIPT', str(PROJECT_ROOT / 'scripts' / 'run_experiment_from_doodad.py')
)
AWS_S3_PATH = os.environ.get('AWS_S3_PATH', '')
DOODAD_DOCKER_IMAGE = os.environ.get('DOODAD_DOCKER_IMAGE', '')
GPU_DOODAD_DOCKER_IMAGE = os.environ.get('GPU_DOODAD_DOCKER_IMAGE', '')
INSTANCE_TYPE = ''
GPU_INSTANCE_TYPE = ''
SPOT_PRICE = 0.0
GPU_SPOT_PRICE = 0.0
REGION_TO_GPU_AWS_IMAGE_ID = {}
OUTPUT_DIR_FOR_DOODAD_TARGET = os.environ.get('DOODAD_OUTPUT_DIR', '/tmp/doodad-output')
SINGULARITY_IMAGE = os.environ.get('SINGULARITY_IMAGE', '')
SINGULARITY_PRE_CMDS = []
SLURM_CPU_CONFIG = {}
SLURM_GPU_CONFIG = {}
SSS_CODE_DIRS_TO_MOUNT = []
SSS_DIR_AND_MOUNT_POINT_MAPPINGS = []
SSS_LOG_DIR = ''
SSS_IMAGE = ''
SSS_RUN_DOODAD_EXPERIMENT_SCRIPT_PATH = ''
SSS_PRE_CMDS = []
GCP_IMAGE_NAME = ''
GCP_GPU_IMAGE_NAME = ''
GCP_BUCKET_NAME = ''
GCP_DEFAULT_KWARGS = {}
