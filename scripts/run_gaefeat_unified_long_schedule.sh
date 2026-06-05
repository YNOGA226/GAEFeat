#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COCO_ROOT="${COCO_ROOT:-${ROOT_DIR}/data/coco_20k}"
MEGADEPTH_ROOT="${MEGADEPTH_ROOT:-${ROOT_DIR}/data/MegaDepth}"
ROBOT_ROOT="${ROBOT_ROOT:-${ROOT_DIR}/data/robot_dataset}"
OUT_ROOT="${ROOT_DIR}/trained_weights/GAEFeat_unified_long"

plan="${1:-full}"
gpu="${2:-0}"
init_ckpt="${3:-}"

usage() {
  cat <<EOF
Usage: $0 <full|stage_a|stage_b|stage_c|stage_d> [gpu] [init_ckpt]

An init checkpoint must be provided for staged continuation workflows.

This schedule alternates general-domain and robot-domain updates so the model
keeps HPatches performance while preserving near-field robot/video geometry.
EOF
}

if [[ "${plan}" == "-h" || "${plan}" == "--help" ]]; then
  usage
  exit 0
fi

mkdir -p "${OUT_ROOT}"
LATEST_FILE="${OUT_ROOT}/latest_checkpoint.txt"

current_ckpt="${init_ckpt}"

if [[ -z "${current_ckpt}" || ! -f "${current_ckpt}" ]]; then
  echo "Init checkpoint not found: ${current_ckpt}" >&2
  exit 2
fi

run_general_block() {
  local name="$1"
  local steps="$2"
  local freeze_backbone="$3"
  local lambda_boost="$4"
  local lambda_normal="$5"
  local lambda_gcons="$6"
  local lr="$7"
  local lr_backbone="$8"
  local lr_heads="$9"
  local lr_geometry="${10}"
  local lr_feature_boost="${11}"
  local out_dir="${OUT_ROOT}/${name}"

  mkdir -p "${out_dir}"

  echo
  echo "=== General Block: ${name} ==="
  echo "init: ${current_ckpt}"
  echo "steps: ${steps}, freeze_backbone: ${freeze_backbone}"

  local cmd=(
    "${PYTHON_BIN}" "${ROOT_DIR}/train_gaefeat.py"
    --name "${name}"
    --use_coco
    --use_megadepth
    --coco_root_path "${COCO_ROOT}"
    --megadepth_root_path "${MEGADEPTH_ROOT}"
    --init_weight "${current_ckpt}"
    --ckpt_save_path "${out_dir}"
    --n_steps "${steps}"
    --coco_batch_size 4
    --megadepth_batch_size 6
    --num_workers 8
    --lr "${lr}"
    --lr_backbone "${lr_backbone}"
    --lr_heads "${lr_heads}"
    --lr_geometry "${lr_geometry}"
    --lr_feature_boost "${lr_feature_boost}"
    --lambda_desc 1.0
    --lambda_boost_desc "${lambda_boost}"
    --lambda_keypoint 1.0
    --lambda_normal "${lambda_normal}"
    --lambda_geometry_consistency "${lambda_gcons}"
    --device_num "${gpu}"
    --save_ckpt_every "${steps}"
  )

  if [[ "${freeze_backbone}" == "1" ]]; then
    cmd+=(--freeze_backbone)
  fi

  "${cmd[@]}"

  current_ckpt="${out_dir}/${name}_${steps}.pth"
  echo "${current_ckpt}" | tee "${LATEST_FILE}" >/dev/null
}

run_robot_block() {
  local name="$1"
  local steps="$2"
  local freeze_backbone="$3"
  local lambda_boost="$4"
  local lambda_normal="$5"
  local lambda_gcons="$6"
  local lr="$7"
  local out_dir="${OUT_ROOT}/${name}"

  mkdir -p "${out_dir}"

  echo
  echo "=== Robot Block: ${name} ==="
  echo "init: ${current_ckpt}"
  echo "steps: ${steps}, freeze_backbone: ${freeze_backbone}"

  local cmd=(
    "${PYTHON_BIN}" "${ROOT_DIR}/train_gaefeat_robot.py"
    --name "${name}"
    --dataset-root "${ROBOT_ROOT}"
    --pairs robot_pairs_handeye.json
    --init-weight "${current_ckpt}"
    --ckpt-save-path "${out_dir}"
    --n-steps "${steps}"
    --batch-size 8
    --num-workers 4
    --max-corrs 4096
    --lr "${lr}"
    --lambda-desc 1.0
    --lambda-boost-desc "${lambda_boost}"
    --lambda-keypoint 1.0
    --lambda-normal "${lambda_normal}"
    --lambda-geometry-consistency "${lambda_gcons}"
    --device-num "${gpu}"
    --save-ckpt-every "${steps}"
  )

  if [[ "${freeze_backbone}" == "1" ]]; then
    cmd+=(--freeze-backbone)
  else
    cmd+=(--train-backbone)
  fi

  "${cmd[@]}"

  current_ckpt="${out_dir}/${name}_${steps}.pth"
  echo "${current_ckpt}" | tee "${LATEST_FILE}" >/dev/null
}

run_stage_a() {
  local cycle
  for cycle in 1 2 3; do
    run_general_block "GAEFeat_unified_stageA_gen$(printf '%02d' "${cycle}")" 1000 1 0.20 0.50 0.03 5e-5 5e-6 5e-5 8e-5 3e-5
    run_robot_block "GAEFeat_unified_stageA_robot$(printf '%02d' "${cycle}")" 500 1 0.20 0.20 0.03 5e-5
  done

  for cycle in 4 5; do
    run_general_block "GAEFeat_unified_stageA_gen$(printf '%02d' "${cycle}")" 1000 0 0.20 0.50 0.03 4e-5 5e-6 4e-5 6e-5 3e-5
    run_robot_block "GAEFeat_unified_stageA_robot$(printf '%02d' "${cycle}")" 500 1 0.20 0.20 0.03 4e-5
  done
}

run_stage_b() {
  local cycle
  for cycle in 1 2 3 4 5 6; do
    run_general_block "GAEFeat_unified_stageB_gen$(printf '%02d' "${cycle}")" 1000 0 0.30 0.60 0.03 3e-5 5e-6 3e-5 5e-5 3e-5
    run_robot_block "GAEFeat_unified_stageB_robot$(printf '%02d' "${cycle}")" 1000 1 0.30 0.20 0.03 3e-5
  done
}

run_stage_c() {
  local cycle
  for cycle in 1 2 3 4; do
    run_general_block "GAEFeat_unified_stageC_gen$(printf '%02d' "${cycle}")" 500 0 0.30 0.75 0.04 1.5e-5 3e-6 1.5e-5 2.5e-5 1.5e-5
    run_robot_block "GAEFeat_unified_stageC_robot$(printf '%02d' "${cycle}")" 1000 1 0.30 0.20 0.04 2e-5
  done
}

run_stage_d() {
  run_robot_block "GAEFeat_unified_stageD_robot01" 2000 1 0.25 0.20 0.04 1e-5
}

cd "${ROOT_DIR}"

echo "Unified long schedule"
echo "plan: ${plan}"
echo "gpu: ${gpu}"
echo "init: ${current_ckpt}"
echo

case "${plan}" in
  full)
    run_stage_a
    run_stage_b
    run_stage_c
    run_stage_d
    ;;
  stage_a)
    run_stage_a
    ;;
  stage_b)
    run_stage_b
    ;;
  stage_c)
    run_stage_c
    ;;
  stage_d)
    run_stage_d
    ;;
  *)
    usage
    exit 2
    ;;
esac

echo
echo "Final checkpoint: ${current_ckpt}"
