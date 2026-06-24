#!/bin/bash
# Evaluate a UniVLA checkpoint on the Libero-90 suite.
#
# Usage:
#   bash run_eval_libero90_univla.sh <ckpt_dir>
#
# Args:
#   ckpt_dir  — path to the trained UniVLA checkpoint (the dir that contains
#               config.json + model-0000*.safetensors, e.g.
#               /home/ubuntu/UniVLA_assets/logs/UNIVLA_LIBERO90_VIDEO_BS192_8K/checkpoint-8000)
#
# Env overrides:
#   GPU=0  — which physical GPU to bind (default 0; make sure it's free)
#   CACHE_ROOT=...  — where eval logs + rollout gifs go
#
# The --task_suite_name libero_90 is supported natively by evaluate_libero_emu.py.
set -euo pipefail

CKPT_DIR=${1:?"usage: $0 <ckpt_dir>"}
GPU=${GPU:-0}
CACHE_ROOT=${CACHE_ROOT:-/home/ubuntu/UniVLA_assets/logs/eval_libero90}
TASK_SUITE=${TASK_SUITE:-libero_90}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-20}

export CUDA_VISIBLE_DEVICES=$GPU
export ARNOLD_WORKER_GPU=1
export ARNOLD_WORKER_NUM=1
export ARNOLD_ID=0
export RANK=0
export OMP_NUM_THREADS=16
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

REPO=/home/ubuntu/UniVLA
export PYTHONPATH=$REPO

cd "$REPO/reference/RoboVLMs"
source /home/ubuntu/UniVLA/.venv/bin/activate

mkdir -p "$CACHE_ROOT"

echo "=== UniVLA Libero-${TASK_SUITE#libero_} evaluation ==="
echo "Checkpoint  : $CKPT_DIR"
echo "Task suite  : $TASK_SUITE"
echo "GPU         : $GPU"
echo "Trials/task : $NUM_TRIALS_PER_TASK"
echo "Log dir     : $CACHE_ROOT"

ASSETS=/home/ubuntu/UniVLA_assets
VQ_HUB=${VQ_HUB:-${ASSETS}/checkpoints/UniVLA_releases/WORLD_MODEL_POSTTRAIN}
VISION_HUB=${VISION_HUB:-${ASSETS}/checkpoints/Emu3-VisionTokenizer}
# Model wrapper reads this env var to find the FAST action tokenizer.
export FAST_ACTION_TOKENIZER_PATH=${FAST_ACTION_TOKENIZER_PATH:-${ASSETS}/checkpoints/fast}
# Use libero_90-specific action q01/q99 (from our pickle gen) instead of the
# paper's hardcoded values that assume modified_libero_rlds (4 suites only).
export LIBERO_NORM_STATS_JSON=${LIBERO_NORM_STATS_JSON:-${ASSETS}/normalizer/libero_90/norm_stats.json}

python eval/libero/evaluate_libero_emu.py \
    --emu_hub "$CKPT_DIR" \
    --vq_hub "$VQ_HUB" \
    --vision_hub "$VISION_HUB" \
    --no_nccl \
    --no_action_ensemble \
    --task_suite_name "$TASK_SUITE" \
    --num_trials_per_task "$NUM_TRIALS_PER_TASK" \
    --cache_root "$CACHE_ROOT"
