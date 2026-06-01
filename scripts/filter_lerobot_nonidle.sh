#!/bin/bash
# ============================================================================
# LeRobot 数据集静止帧过滤脚本
#
# 从 LeRobot 数据集的 parquet 文件中检测静止帧，生成 JSON 映射文件。
# 训练时 data loader 根据此 JSON 跳过静止帧，无需重新生成数据集。
#
# 过滤逻辑（参考 examples/droid/compute_droid_nonidle_ranges.py）：
#   1. 计算相邻帧的状态变化量
#   2. 状态变化 < 1e-3 的帧标记为静止帧
#   3. 连续静止帧 >= MIN_IDLE_LEN 的片段全部剔除
#   4. 连续非静止帧 < MIN_NON_IDLE_LEN 的片段也剔除
#   5. 每个保留的片段末尾裁掉 FILTER_LAST_N 帧
#
# 使用方式：
#   chmod +x scripts/filter_lerobot_nonidle.sh
#   bash scripts/filter_lerobot_nonidle.sh
#
# 可调参数说明见下方变量区。
# ============================================================================

set -euo pipefail

# ============================================================================
# 可调参数
# ============================================================================

# 源数据集 repo_id（HuggingFace 或本地缓存路径）
SOURCE_REPO_ID="dyx/cube_10Hz"

# JSON 映射文件的保存路径
OUTPUT_PATH="assets/cube_nonidle_ranges_10Hz.json"

# 用于静止检测的状态字段名
#   - ALOHA 数据通常为 "observation.state"
#   - DROID 数据通常为 "joint_position"
#   不确定时可以先用 uv run python -c "
#       from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
#       d = LeRobotDataset('$SOURCE_REPO_ID', delta_timestamps=None)
#       print([k for k in d.meta.features if 'state' in k.lower() or 'joint' in k.lower()])
#   "
STATE_KEY="observation.state"

# 连续静止帧超过此数量的片段会被全部过滤（参考 DROID: 7）
MIN_IDLE_LEN=5

# 连续非静止帧低于此数量的片段会被全部过滤（参考 DROID: 16, ~1秒）
MIN_NON_IDLE_LEN=0

# 每个保留片段的末尾裁掉此数量的帧（参考 DROID: 10）
FILTER_LAST_N=0

# ============================================================================
# 执行
# ============================================================================

cd "$(dirname "$0")/.."

echo "============================================"
echo "  Source:         ${SOURCE_REPO_ID}"
echo "  Output:         ${OUTPUT_PATH}"
echo "  State Key:      ${STATE_KEY}"
echo "  Min Idle Len:   ${MIN_IDLE_LEN}"
echo "  Min Non-Idle:   ${MIN_NON_IDLE_LEN}"
echo "  Filter Last N:  ${FILTER_LAST_N}"
echo "============================================"

uv run scripts/compute_lerobot_nonidle_ranges.py \
    --repo_id "${SOURCE_REPO_ID}" \
    --root "${HOME}/ocean/huggingface_cache/lerobot/dyx/cube_10Hz" \
    --output_path "${OUTPUT_PATH}" \
    --state_key "${STATE_KEY}" \
    --min_idle_len "${MIN_IDLE_LEN}" \
    --min_non_idle_len "${MIN_NON_IDLE_LEN}" \
    --filter_last_n "${FILTER_LAST_N}"

echo "============================================"
echo "  Computing finished."
echo "  Ranges saved to: ${OUTPUT_PATH}"
echo ""
echo "  To use in training, add to your DataConfig:"
echo "    filter_dict_path=\"${OUTPUT_PATH}\""
echo "============================================"
