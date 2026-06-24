#!/bin/bash
# Train UniVLA video-SFT on libero_90, starting from WORLD_MODEL_POSTTRAIN
# (which has no LIBERO data in its pretraining mix — see
# tools/process/post_train/ for the source list).
#
# Usage:
#   GPUS=0,1,2,3,4,5,6,7 bash scripts/simulator/libero/train_libero90_video.sh
# Override step count, batch, etc. via env vars below.
set -euo pipefail

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NGPUS=${#GPU_ARR[@]}
export CUDA_VISIBLE_DEVICES="$GPUS"

WORLD_SIZE=${WORLD_SIZE:-1}
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23456}

REPO=/home/ubuntu/UniVLA
ASSETS=/home/ubuntu/UniVLA_assets
DATAPATH="${ASSETS}/meta/libero_90_norm.pkl"
ACTION_TOKENIZER_PATH="${ASSETS}/checkpoints/fast"
INIT_CKPT="${ASSETS}/checkpoints/UniVLA_releases/WORLD_MODEL_POSTTRAIN"
EXP_NAME=${EXP_NAME:-UNIVLA_LIBERO90_VIDEO_BS192_8K}
OUTPUT_DIR="${ASSETS}/logs/${EXP_NAME}"

# Effective batch tracking — reference recipe (libero_4suites): per_device=3,
# grad_accum=8, world_size=8 → effective 192. Match that here. Override to scale
# down for fewer GPUs (e.g. NGPUS=4 → grad_accum=16 keeps effective batch).
PER_DEVICE_BS=${PER_DEVICE_BS:-3}
GRAD_ACCUM=${GRAD_ACCUM:-$((192 / PER_DEVICE_BS / NGPUS))}
MAX_STEPS=${MAX_STEPS:-8000}

cd "$REPO"
source /home/ubuntu/UniVLA/.venv/bin/activate
export PYTHONPATH=$(pwd)
mkdir -p "$OUTPUT_DIR"

echo "=== libero_90 SFT ==="
echo "GPUs            : $GPUS  (NGPUS=$NGPUS)"
echo "Init checkpoint : $INIT_CKPT"
echo "Data pickle     : $DATAPATH"
echo "Output          : $OUTPUT_DIR"
echo "Per-device BS   : $PER_DEVICE_BS   Grad accum: $GRAD_ACCUM   eff BS: $((PER_DEVICE_BS * GRAD_ACCUM * NGPUS))"
echo "Max steps       : $MAX_STEPS"

LOGFILE="${OUTPUT_DIR}/train.log"
echo "Log file       : $LOGFILE"
echo

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=${WORLD_SIZE} \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_moe.py \
    --model_name_or_path "${INIT_CKPT}" \
    --model_config_path configs/moe_fast_video.json \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir "${OUTPUT_DIR}" \
    --learning_rate 8e-5 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 5e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path "${DATAPATH}" \
    --max_steps ${MAX_STEPS} \
    --dataloader_num_workers 12 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --warmup_steps 50 \
    --per_device_train_batch_size ${PER_DEVICE_BS} \
    --frames 2 \
    --action_frames 10 \
    --max_position_embeddings 3200 \
    --seed 42 \
    --logging_steps 20 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --save_strategy steps \
    --save_steps 2000 \
    --eval_strategy no \
    --apply_loss_on_only_vision False \
    --apply_loss_on_only_action True \
    --actions True \
    --actions_format "fast" \
    --use_gripper True \
    --video_format "interleave" \
    --action_tokenizer_path "${ACTION_TOKENIZER_PATH}" \
    2>&1 | stdbuf -oL -eL tee "$LOGFILE"
