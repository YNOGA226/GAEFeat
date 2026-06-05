#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INIT_WEIGHT="${INIT_WEIGHT:-}"
COCO_ROOT="${COCO_ROOT:-${ROOT_DIR}/data/coco_20k}"
MEGADEPTH_ROOT="${MEGADEPTH_ROOT:-${ROOT_DIR}/data/MegaDepth}"
ROBOT_ROOT="${ROBOT_ROOT:-${ROOT_DIR}/data/robot_dataset}"

stage="${1:-}"
gpu="${2:-0}"

if [[ -z "${stage}" ]]; then
  echo "Usage: $0 <robot_warmup|general_long|robot_finetune|scratch_general> [gpu] [init_checkpoint]"
  exit 2
fi

if [[ $# -ge 3 ]]; then
  INIT_WEIGHT="$3"
fi

cd "${ROOT_DIR}"

case "${stage}" in
  robot_warmup)
    "${PYTHON_BIN}" train_gaefeat_robot.py \
      --name GAEFeat_geom_robot_warmup_10k \
      --dataset-root "${ROBOT_ROOT}" \
      --pairs robot_pairs_handeye.json \
      --init-weight "${INIT_WEIGHT}" \
      --ckpt-save-path "${ROOT_DIR}/trained_weights/GAEFeat_geom_robot_warmup_10k" \
      --n-steps 10000 \
      --batch-size 8 \
      --num-workers 4 \
      --max-corrs 2048 \
      --lr 1e-4 \
      --lambda-boost-desc 0.2 \
      --lambda-geometry-consistency 0.1 \
      --freeze-feature-booster \
      --device-num "${gpu}" \
      --save-ckpt-every 1000
    ;;

  general_long)
    "${PYTHON_BIN}" train_gaefeat.py \
      --name GAEFeat_geom_general_30k \
      --use_coco \
      --use_megadepth \
      --coco_root_path "${COCO_ROOT}" \
      --megadepth_root_path "${MEGADEPTH_ROOT}" \
      --init_weight "${INIT_WEIGHT}" \
      --ckpt_save_path "${ROOT_DIR}/trained_weights/GAEFeat_geom_general_30k" \
      --n_steps 30000 \
      --coco_batch_size 4 \
      --megadepth_batch_size 6 \
      --num_workers 8 \
      --lr 5e-5 \
      --lr_backbone 1e-5 \
      --lr_heads 5e-5 \
      --lr_geometry 1e-4 \
      --lr_feature_boost 1e-5 \
      --lambda_desc 1.0 \
      --lambda_boost_desc 0.0 \
      --lambda_keypoint 1.0 \
      --lambda_normal 1.0 \
      --lambda_geometry_consistency 0.05 \
      --freeze_backbone \
      --freeze_feature_booster \
      --device_num "${gpu}" \
      --save_ckpt_every 1000
    ;;

  robot_finetune)
    init="${INIT_WEIGHT}"
    if [[ -z "${init}" ]]; then
      echo "robot_finetune requires an init checkpoint via argument 3 or INIT_WEIGHT." >&2
      exit 2
    fi
    "${PYTHON_BIN}" train_gaefeat_robot.py \
      --name GAEFeat_geom_robot_finetune_30k \
      --dataset-root "${ROBOT_ROOT}" \
      --pairs robot_pairs_handeye.json \
      --init-weight "${init}" \
      --ckpt-save-path "${ROOT_DIR}/trained_weights/GAEFeat_geom_robot_finetune_30k" \
      --n-steps 30000 \
      --batch-size 8 \
      --num-workers 4 \
      --max-corrs 4096 \
      --lr 5e-5 \
      --lambda-boost-desc 0.2 \
      --lambda-geometry-consistency 0.05 \
      --device-num "${gpu}" \
      --save-ckpt-every 1000
    ;;

  scratch_general)
    "${PYTHON_BIN}" train_gaefeat.py \
      --name GAEFeat_geom_scratch_general_160k \
      --use_coco \
      --use_megadepth \
      --coco_root_path "${COCO_ROOT}" \
      --megadepth_root_path "${MEGADEPTH_ROOT}" \
      --init_weight "" \
      --ckpt_save_path "${ROOT_DIR}/trained_weights/GAEFeat_geom_scratch_general_160k" \
      --n_steps 160000 \
      --coco_batch_size 4 \
      --megadepth_batch_size 6 \
      --num_workers 8 \
      --lr 3e-4 \
      --lambda_desc 1.0 \
      --lambda_boost_desc 0.0 \
      --lambda_keypoint 1.0 \
      --lambda_normal 1.0 \
      --lambda_geometry_consistency 0.02 \
      --freeze_feature_booster \
      --device_num "${gpu}" \
      --save_ckpt_every 2000
    ;;

  *)
    echo "Unknown stage: ${stage}"
    exit 2
    ;;
esac
