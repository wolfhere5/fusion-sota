#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="python3"
DATASET="MSRS-wrap"
TRAIN_ROOT="$SCRIPT_DIR/../Datasets/MSRS-wrap"
TEST_ROOT="$SCRIPT_DIR/../Datasets/MSRS-wrap"
CHECKPOINT_ROOT="./checkpoint"

FU_BATCH_SIZE=8
REG_BATCH_SIZE=2
FU_GPU_IDS="0"
REG_GPU_IDS="0"
TEST_GPU="0"
NTHREADS=16

FU_VIS_FREQ=5
FU_VIS_NUM=4

CROP_H=""
CROP_W=""
N_EP_FU=""
N_EP_REG=""
TEST_WARP_FOLDER=""
TEST_MOVING_MODAL="auto"
DRY_RUN=0

count_gpu_ids() {
  local ids="$1"
  local old_ifs="$IFS"
  local arr=()
  IFS=',' read -r -a arr <<< "$ids"
  IFS="$old_ifs"
  echo "${#arr[@]}"
}

usage() {
  cat <<'EOF'
用法:
  bash run_c2rf_pipeline.sh [选项]

默认流程:
  1. 训练融合模型 train_Fu.py
  2. 训练配准模型 train_Reg.py
  3. 执行测试 test.py

常用选项:
  --dataset NAME              数据集名称, 默认: MSRS-wrap
  --train-root PATH           训练数据根目录, 默认: ../Datasets/MSRS-wrap
  --test-root PATH            测试数据根目录, 默认: ../Datasets/MSRS-wrap
  --checkpoint-root PATH      checkpoint 根目录, 默认: ./checkpoint

  --fu-batch-size N           融合训练 batch size, 默认: 8
  --reg-batch-size N          配准训练 batch size, 默认: 2
  --fu-gpu-ids IDS            融合训练使用的 GPU, 例如: 0 或 0,1
  --reg-gpu-ids IDS           配准训练使用的 GPU, 例如: 0 或 0,1
  --test-gpu ID               测试使用的单卡 GPU, 默认: 0
  --nthreads N                DataLoader 线程数, 默认: 16

  --crop-h N                  可选, 覆盖 crop_h
  --crop-w N                  可选, 覆盖 crop_w
  --n-ep-fu N                 可选, 覆盖 n_ep_Fu
  --n-ep-reg N                可选, 覆盖 n_ep

  --fu-vis-freq N             融合训练可视化频率, 默认: 5
  --fu-vis-num N              每张融合训练预览图最多样本数, 默认: 4

  --test-warp-folder NAME     可选, 显式指定测试 warped 文件夹
  --test-moving-modal MODE    可选, auto/vi/ir, 默认: auto

  --python BIN                Python 命令, 默认: python3
  --dry-run                   只打印命令, 不执行
  --help                      显示帮助

示例:
  bash run_c2rf_pipeline.sh \
    --dataset MSRS-wrap \
    --train-root ../Datasets/MSRS-wrap \
    --test-root ../Datasets/MSRS-wrap \
    --fu-batch-size 8 \
    --reg-batch-size 2 \
    --fu-gpu-ids 0,1 \
    --reg-gpu-ids 0,1 \
    --test-gpu 0
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --train-root)
      TRAIN_ROOT="$2"
      shift 2
      ;;
    --test-root)
      TEST_ROOT="$2"
      shift 2
      ;;
    --checkpoint-root)
      CHECKPOINT_ROOT="$2"
      shift 2
      ;;
    --fu-batch-size)
      FU_BATCH_SIZE="$2"
      shift 2
      ;;
    --reg-batch-size)
      REG_BATCH_SIZE="$2"
      shift 2
      ;;
    --fu-gpu-ids)
      FU_GPU_IDS="$2"
      shift 2
      ;;
    --reg-gpu-ids)
      REG_GPU_IDS="$2"
      shift 2
      ;;
    --test-gpu)
      TEST_GPU="$2"
      shift 2
      ;;
    --nthreads)
      NTHREADS="$2"
      shift 2
      ;;
    --crop-h)
      CROP_H="$2"
      shift 2
      ;;
    --crop-w)
      CROP_W="$2"
      shift 2
      ;;
    --n-ep-fu)
      N_EP_FU="$2"
      shift 2
      ;;
    --n-ep-reg)
      N_EP_REG="$2"
      shift 2
      ;;
    --fu-vis-freq)
      FU_VIS_FREQ="$2"
      shift 2
      ;;
    --fu-vis-num)
      FU_VIS_NUM="$2"
      shift 2
      ;;
    --test-warp-folder)
      TEST_WARP_FOLDER="$2"
      shift 2
      ;;
    --test-moving-modal)
      TEST_MOVING_MODAL="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage
      exit 1
      ;;
  esac
done

FU_CMD=(
  "$PYTHON_BIN" train_Fu.py
  --dataset "$DATASET"
  --train_dataroot "$TRAIN_ROOT"
  --checkpoint_root "$CHECKPOINT_ROOT"
  --batch_size "$FU_BATCH_SIZE"
  --nThreads "$NTHREADS"
  --fu_vis_freq "$FU_VIS_FREQ"
  --fu_vis_num "$FU_VIS_NUM"
  --gpu_ids "$FU_GPU_IDS"
)

REG_CMD=(
  "$PYTHON_BIN" train_Reg.py
  --dataset "$DATASET"
  --train_dataroot "$TRAIN_ROOT"
  --checkpoint_root "$CHECKPOINT_ROOT"
  --batch_size "$REG_BATCH_SIZE"
  --nThreads "$NTHREADS"
  --gpu_ids "$REG_GPU_IDS"
)

TEST_CMD=(
  "$PYTHON_BIN" test.py
  --dataset "$DATASET"
  --test_dataroot "$TEST_ROOT"
  --checkpoint_root "$CHECKPOINT_ROOT"
  --gpu "$TEST_GPU"
  --test_moving_modal "$TEST_MOVING_MODAL"
)

if [[ -n "$CROP_H" ]]; then
  FU_CMD+=( --crop_h "$CROP_H" )
  REG_CMD+=( --crop_h "$CROP_H" )
fi

if [[ -n "$CROP_W" ]]; then
  FU_CMD+=( --crop_w "$CROP_W" )
  REG_CMD+=( --crop_w "$CROP_W" )
fi

if [[ -n "$N_EP_FU" ]]; then
  FU_CMD+=( --n_ep_Fu "$N_EP_FU" )
fi

if [[ -n "$N_EP_REG" ]]; then
  REG_CMD+=( --n_ep "$N_EP_REG" )
fi

if [[ -n "$TEST_WARP_FOLDER" ]]; then
  TEST_CMD+=( --test_warp_folder "$TEST_WARP_FOLDER" )
fi

FU_GPU_COUNT="$(count_gpu_ids "$FU_GPU_IDS")"
REG_GPU_COUNT="$(count_gpu_ids "$REG_GPU_IDS")"

if (( FU_BATCH_SIZE < 2 * FU_GPU_COUNT )); then
  echo "错误: train_Fu 的 --fu-batch-size 必须至少为 $((2 * FU_GPU_COUNT))，当前为 $FU_BATCH_SIZE，GPU 为 $FU_GPU_IDS" >&2
  exit 1
fi

if (( REG_BATCH_SIZE < REG_GPU_COUNT )); then
  echo "错误: train_Reg 的 --reg-batch-size 必须至少为 $REG_GPU_COUNT，当前为 $REG_BATCH_SIZE，GPU 为 $REG_GPU_IDS" >&2
  exit 1
fi

echo "================ C2RF Full Pipeline ================"
printf 'Dataset: %s\n' "$DATASET"
printf 'Train root: %s\n' "$TRAIN_ROOT"
printf 'Test root: %s\n' "$TEST_ROOT"
printf 'Checkpoint root: %s\n' "$CHECKPOINT_ROOT"
printf 'FU batch size: %s | FU GPUs: %s\n' "$FU_BATCH_SIZE" "$FU_GPU_IDS"
printf 'REG batch size: %s | REG GPUs: %s\n' "$REG_BATCH_SIZE" "$REG_GPU_IDS"
printf 'Test GPU: %s\n' "$TEST_GPU"
echo

printf 'Step 1 command:\n%s\n\n' "${FU_CMD[*]}"
printf 'Step 2 command:\n%s\n\n' "${REG_CMD[*]}"
printf 'Step 3 command:\n%s\n\n' "${TEST_CMD[*]}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run enabled. No command was executed."
  exit 0
fi

echo "========== Step 1/3: train_Fu.py =========="
"${FU_CMD[@]}"

echo "========== Step 2/3: train_Reg.py =========="
"${REG_CMD[@]}"

echo "========== Step 3/3: test.py =========="
"${TEST_CMD[@]}"

echo "Pipeline finished successfully."
