#!/bin/bash
# ============================================================================
# 计算归一化统计量（mean/std）
#
# 使用方式：
#   bash scripts/compute_norm_stats.sh          # 使用全部3个相机
#   MAIN_CAM_ONLY=1 bash scripts/compute_norm_stats.sh  # 仅主相机
# ============================================================================

set -euo pipefail

# 训练配置名
CONFIG_NAME="pi05_clothes"

# 是否仅使用主相机画面（0=全部相机，1=仅主相机cam_high）
MAIN_CAM_ONLY="${MAIN_CAM_ONLY:-0}"

if [ "${MAIN_CAM_ONLY}" = "1" ]; then
    CONFIG_NAME="pi05_clothes_main_cam"
    echo "[INFO] MAIN_CAM_ONLY=1，使用仅主相机配置: ${CONFIG_NAME}"
fi

echo "Computing norm stats for config: ${CONFIG_NAME}"
uv run scripts/compute_norm_stats.py --config-name "${CONFIG_NAME}"
