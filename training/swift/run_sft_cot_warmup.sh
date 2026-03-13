#!/bin/bash
# Qwen3-VL-8B CoT SFT warmup：从 stage1 checkpoint 继续，教会模型新的结构化 CoT 输出协议。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-}"
MODEL="${MODEL:-}"
N_GPUS="${N_GPUS:-${NPROC_PER_NODE:-8}}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
TRAIN_FILE="${TRAIN_FILE:-$PROJECT_DIR/prepared_data/swift/cot_sft/cot_sft_train.jsonl}"
VAL_FILE="${VAL_FILE:-$PROJECT_DIR/prepared_data/swift/cot_sft/cot_sft_test.jsonl}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
MAX_STEPS="${MAX_STEPS:-200}"
SAVE_STEPS="${SAVE_STEPS:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/output/swift_cot_sft_warmup_qwen3vl8b}"
DEEPSPEED_STAGE="${DEEPSPEED_STAGE:-zero3}"
SYNC_ROOT="${SYNC_ROOT:-${PRIMUS_OUTPUT_DIR:-$PROJECT_DIR/output/.swift_sync}}"

if [ "$NNODES" -gt 1 ]; then
    DEFAULT_GRAD_ACCUM_STEPS=4
else
    DEFAULT_GRAD_ACCUM_STEPS=8
fi
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-$DEFAULT_GRAD_ACCUM_STEPS}"

resolve_reference() {
    local input_path="$1"
    if [ -z "$input_path" ]; then
        return 0
    fi
    if [ ! -e "$input_path" ]; then
        echo "$input_path"
        return 0
    fi
    if [ -d "$input_path" ] && [[ "$(basename "$input_path")" != checkpoint-* ]]; then
        local latest_checkpoint
        latest_checkpoint=$(find "$input_path" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)
        if [ -n "$latest_checkpoint" ]; then
            echo "$latest_checkpoint"
            return 0
        fi
    fi
    echo "$input_path"
}

sync_nodes() {
    local stage_name="$1"
    if [ "$NNODES" -le 1 ]; then
        return 0
    fi
    local sync_dir="$SYNC_ROOT/${stage_name}_${MASTER_PORT}"
    local local_ip
    local_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    if [ -z "$local_ip" ]; then
        local_ip="$(hostname)"
    fi
    mkdir -p "$sync_dir"
    echo "RANK${NODE_RANK} ${local_ip}" > "$sync_dir/common_ip_${NODE_RANK}.txt"
    echo "等待多节点同步: $sync_dir (${NODE_RANK}/${NNODES})"
    while true; do
        local ready_count
        ready_count=$(find "$sync_dir" -maxdepth 1 -type f -name 'common_ip_*' | wc -l | tr -d ' ')
        if [ "$ready_count" -ge "$NNODES" ]; then
            break
        fi
        sleep 2
    done
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2 ;;
        --stage1-checkpoint) STAGE1_CHECKPOINT="$2"; shift 2 ;;
        --gpus) N_GPUS="$2"; shift 2 ;;
        --nnodes) NNODES="$2"; shift 2 ;;
        --node-rank) NODE_RANK="$2"; shift 2 ;;
        --master-addr) MASTER_ADDR="$2"; shift 2 ;;
        --master-port) MASTER_PORT="$2"; shift 2 ;;
        --train-file) TRAIN_FILE="$2"; shift 2 ;;
        --val-file) VAL_FILE="$2"; shift 2 ;;
        --epochs) NUM_EPOCHS="$2"; shift 2 ;;
        --learning-rate) LEARNING_RATE="$2"; shift 2 ;;
        --max-length) MAX_LENGTH="$2"; shift 2 ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --save-steps) SAVE_STEPS="$2"; shift 2 ;;
        --grad-accum) GRAD_ACCUM_STEPS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --sync-root) SYNC_ROOT="$2"; shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

if [ -z "$MODEL" ] && [ -n "$STAGE1_CHECKPOINT" ]; then
    MODEL="$STAGE1_CHECKPOINT"
fi

if [ -z "$MODEL" ]; then
    echo "错误: 请通过 --stage1-checkpoint 或 --model 指定 warmup 起始 checkpoint"
    exit 1
fi

MODEL="$(resolve_reference "$MODEL")"

if [ ! -f "$TRAIN_FILE" ]; then
    echo "错误: 训练数据不存在: $TRAIN_FILE"
    echo "请先运行: python training/swift/prepare_swift_data.py --mode cot-sft --data-dir data-gen/output"
    exit 1
fi

mkdir -p "$OUTPUT_DIR" "$SYNC_ROOT"
sync_nodes "cot_sft_warmup"

echo "=== Qwen3-VL-8B / ms-swift CoT SFT warmup ==="
echo "模型:        $MODEL"
echo "GPU:         $N_GPUS"
echo "节点:        $NNODES (node_rank=$NODE_RANK)"
echo "训练数据:    $TRAIN_FILE"
echo "验证数据:    $VAL_FILE"
echo "epochs:      $NUM_EPOCHS"
echo "lr:          $LEARNING_RATE"
echo "max_length:  $MAX_LENGTH"
echo "max_steps:   $MAX_STEPS"
echo "grad_accum:  $GRAD_ACCUM_STEPS"
echo "save_steps:  $SAVE_STEPS"
echo "输出目录:    $OUTPUT_DIR"
echo ""

env \
    NPROC_PER_NODE="$N_GPUS" \
    NNODES="$NNODES" \
    NODE_RANK="$NODE_RANK" \
    MASTER_ADDR="$MASTER_ADDR" \
    MASTER_PORT="$MASTER_PORT" \
    swift sft \
    --model "$MODEL" \
    --train_type full \
    --dataset "$TRAIN_FILE" \
    --val_dataset "$VAL_FILE" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
    --learning_rate "$LEARNING_RATE" \
    --num_train_epochs "$NUM_EPOCHS" \
    --max_length "$MAX_LENGTH" \
    --max_steps "$MAX_STEPS" \
    --warmup_ratio 0.05 \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --eval_strategy steps \
    --eval_steps "$SAVE_STEPS" \
    --logging_steps 5 \
    --enable_thinking true \
    --bf16 true \
    --deepspeed "$DEEPSPEED_STAGE" \
    --gradient_checkpointing true \
    --output_dir "$OUTPUT_DIR"
