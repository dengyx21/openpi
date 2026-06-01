"""
Compute non-idle frame ranges for a LeRobot dataset, saving them as a JSON mapping.

This script only reads parquet files (no video decoding), so it's fast. The output
JSON can be consumed by the training data loader to skip idle frames at training time.

Idle detection logic mirrors examples/droid/compute_droid_nonidle_ranges.py:
1. Compute frame-to-frame state differences
2. Mark frames with near-zero state change as "idle"
3. Filter out idle segments >= min_idle_len
4. Filter out non-idle segments < min_non_idle_len
5. Trim the last filter_last_n frames from each keep range

Output JSON format:
    {"<episode_index>": [[start, end], ...], ...}

Where episode_index is the integer episode index and ranges are local frame indices
within that episode.

Usage:
    uv run scripts/compute_lerobot_nonidle_ranges.py \
        --repo_id dyx/cube \
        --output_path assets/cube_nonidle_ranges.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm


def compute_keep_ranges(states, min_idle_len, min_non_idle_len, filter_last_n):
    """Compute which frame ranges to keep based on state changes.

    Args:
        states: numpy array of shape (T, D) — per-frame state vectors.
        min_idle_len: idle segments >= this length are filtered out.
        min_non_idle_len: non-idle segments < this length are filtered out.
        filter_last_n: trim this many frames from the end of each keep range.

    Returns:
        list of (start, end) tuples for ranges to keep (local frame indices within the episode).
    """
    # Frame i is "idle" if state change from frame i-1 is near zero
    state_diff = np.abs(np.diff(states, axis=0))
    is_idle = np.all(state_diff < 1e-3, axis=1)
    is_idle = np.concatenate([[False], is_idle])

    # Find idle/non-idle transitions
    is_idle_padded = np.concatenate([[False], is_idle, [False]])
    is_idle_diff = np.diff(is_idle_padded.astype(int))
    idle_starts = np.where(is_idle_diff == 1)[0]  # non-idle -> idle
    idle_ends = np.where(is_idle_diff == -1)[0]  # idle -> non-idle

    # Filter out idle segments >= min_idle_len
    long_idle_mask = (idle_ends - idle_starts) >= min_idle_len
    idle_starts = idle_starts[long_idle_mask]
    idle_ends = idle_ends[long_idle_mask]

    # Create keep mask
    keep_mask = np.ones(len(states), dtype=bool)
    for start, end in zip(idle_starts, idle_ends):
        keep_mask[start:end] = False

    # Get keep ranges of length >= min_non_idle_len
    keep_padded = np.concatenate([[False], keep_mask, [False]])
    keep_diff = np.diff(keep_padded.astype(int))
    keep_starts = np.where(keep_diff == 1)[0]
    keep_ends = np.where(keep_diff == -1)[0]

    long_keep_mask = (keep_ends - keep_starts) >= min_non_idle_len
    keep_starts = keep_starts[long_keep_mask]
    keep_ends = keep_ends[long_keep_mask]

    # Trim last N frames from each range
    ranges = []
    for start, end in zip(keep_starts, keep_ends):
        new_end = end - filter_last_n
        if new_end > start:
            ranges.append((int(start), int(new_end)))

    return ranges


def main():
    parser = argparse.ArgumentParser(
        description="Compute non-idle frame ranges for a LeRobot dataset"
    )
    parser.add_argument("--repo_id", required=True, help="Source dataset repo_id (e.g., dyx/cube)")
    parser.add_argument(
        "--output_path", required=True, help="Path to save the JSON mapping (e.g., assets/cube_nonidle_ranges.json)"
    )
    parser.add_argument(
        "--state_key",
        default="observation.state",
        help="Key in the dataset for the state vector used for idle detection.",
    )
    parser.add_argument(
        "--min_idle_len",
        type=int,
        default=7,
        help="Idle segments >= this many consecutive frames are filtered out.",
    )
    parser.add_argument(
        "--min_non_idle_len",
        type=int,
        default=16,
        help="Kept segments < this many consecutive frames are filtered out.",
    )
    parser.add_argument(
        "--filter_last_n",
        type=int,
        default=10,
        help="Trim this many frames from the end of each keep range.",
    )
    parser.add_argument("--root", type=str, default=None, help="Override dataset root directory.")
    args = parser.parse_args()

    # Load dataset (parquet files only, no video download)
    print(f"Loading source dataset: {args.repo_id}")
    source = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=None, download_videos=False)

    state_key = args.state_key
    if state_key not in source.meta.features:
        available = [k for k in source.meta.features if "state" in k.lower() or "joint" in k.lower()]
        raise KeyError(
            f"State key '{state_key}' not found in dataset features. "
            f"Available state-like keys: {available}. "
            f"Use --state_key to specify the correct key."
        )

    # Compute keep ranges per episode
    print("Computing keep ranges...")
    all_states = np.stack(source.hf_dataset[state_key])
    ep_data_index = source.episode_data_index
    num_episodes = len(ep_data_index["from"])

    keep_ranges_map = {}  # str(episode_index) -> [[start, end], ...]
    total_original = 0
    total_kept = 0

    for ep_pos in tqdm(range(num_episodes), desc="Analyzing episodes"):
        start_idx = ep_data_index["from"][ep_pos].item()
        end_idx = ep_data_index["to"][ep_pos].item()
        ep_states = all_states[start_idx:end_idx]
        total_original += len(ep_states)

        ranges = compute_keep_ranges(
            ep_states, args.min_idle_len, args.min_non_idle_len, args.filter_last_n
        )
        if ranges:
            episode_index = int(source.hf_dataset["episode_index"][start_idx].item())
            keep_ranges_map[str(episode_index)] = ranges
            total_kept += sum(end - start for start, end in ranges)

    if total_kept == 0:
        print("ERROR: No frames passed the filter. Try lowering --min_idle_len or --min_non_idle_len.")
        return

    total_removed = total_original - total_kept
    print(f"Filtering summary: {total_original:,} total frames -> {total_kept:,} kept frames "
          f"({total_kept / total_original * 100:.1f}% retained, {total_removed:,} frames removed)")

    # Save JSON
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(keep_ranges_map, f)

    print(f"Saved keep ranges to {output_path}")


if __name__ == "__main__":
    main()
