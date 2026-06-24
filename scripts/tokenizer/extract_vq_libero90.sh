#!/bin/bash
# Run Emu3 VQ extraction over libero_90 across the GPUs listed in
# CUDA_VISIBLE_GPUS (default 1,2,3,6 — see `nvidia-smi` for current usage).
# Runs both views (agentview "images" and wrist "gripper_images") sequentially.
set -euo pipefail

GPUS=${GPUS:-1,2,3,6}
IFS=',' read -ra GPU_ARR <<< "$GPUS"
WORLD_SIZE=${#GPU_ARR[@]}

REPO=/home/ubuntu/UniVLA
LOGDIR=/home/ubuntu/UniVLA_assets/logs/vq_extract
mkdir -p "$LOGDIR"

cd "$REPO"
source /home/ubuntu/UniVLA/.venv/bin/activate
export PYTHONPATH=$(pwd)

for VIEW in images gripper_images; do
    echo "=== view=${VIEW}  world_size=${WORLD_SIZE}  GPUs=${GPUS} ==="
    pids=()
    for i in "${!GPU_ARR[@]}"; do
        gpu="${GPU_ARR[$i]}"
        log="${LOGDIR}/${VIEW}_rank${i}_gpu${gpu}.log"
        CUDA_VISIBLE_DEVICES=$gpu python models/tokenizer/emu3_tokenizer_libero90.py \
            --rank $i --world_size $WORLD_SIZE --view $VIEW \
            > "$log" 2>&1 &
        pids+=($!)
        echo "  launched rank=$i on GPU $gpu (PID ${pids[-1]}, log $log)"
    done
    # Wait for all ranks of this view before moving on.
    for p in "${pids[@]}"; do
        wait $p
        echo "  rank PID=$p exited with status $?"
    done
    echo "=== view=${VIEW} done ==="
done
echo "All views complete."
