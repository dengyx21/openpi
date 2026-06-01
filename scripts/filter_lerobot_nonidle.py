"""
Filter a LeRobot dataset to remove idle frames, producing a new LeRobot dataset.

Idle detection mirrors the DROID script (examples/droid/compute_droid_nonidle_ranges.py):
1. Compute frame-to-frame state differences
2. Mark frames with near-zero state change as "idle"
3. Filter out contiguous idle segments >= min_idle_len
4. Filter out contiguous non-idle segments < min_non_idle_len
5. Trim the last filter_last_n frames from each keep range

Unlike the DROID script (which outputs a JSON mapping for RLDS), this script directly
produces a new LeRobot dataset with only the kept frames.

Usage:
    uv run scripts/filter_lerobot_nonidle.py \
        --repo_id dyx/clothes \
        --output_repo_id dyx/clothes_filtered
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from lerobot.common.datasets.utils import DEFAULT_FEATURES
from tqdm import tqdm

DEFAULT_FEATURE_KEYS = set(DEFAULT_FEATURES.keys())


def compute_keep_ranges(states, min_idle_len, min_non_idle_len, filter_last_n):
    """Compute which frame ranges to keep based on state changes.

    Args:
        states: numpy array of shape (T, D) — per-frame state vectors.
        min_idle_len: idle segments >= this length are filtered out.
        min_non_idle_len: non-idle segments < this length are filtered out.
        filter_last_n: trim this many frames from the end of each keep range.

    Returns:
        list of (start, end) tuples for ranges to keep.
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
    parser = argparse.ArgumentParser(description="Filter idle frames from a LeRobot dataset")
    parser.add_argument("--repo_id", required=True, help="Source dataset repo_id (e.g., dyx/clothes)")
    parser.add_argument(
        "--output_repo_id", required=True, help="Output dataset repo_id (e.g., dyx/clothes_filtered)"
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
    parser.add_argument(
        "--image_writer_processes", type=int, default=4, help="Number of image writer worker processes."
    )
    parser.add_argument(
        "--image_writer_threads", type=int, default=4, help="Number of image writer worker threads."
    )
    args = parser.parse_args()

    # ---- Phase 1: Load source dataset ----
    print(f"Loading source dataset: {args.repo_id}")
    source = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=None)

    state_key = args.state_key
    if state_key not in source.meta.features:
        available = [k for k in source.meta.features if "state" in k.lower() or "joint" in k.lower()]
        raise KeyError(
            f"State key '{state_key}' not found in dataset features. "
            f"Available state-like keys: {available}. "
            f"Use --state_key to specify the correct key."
        )

    # ---- Phase 2: Compute keep ranges per episode ----
    print("Computing keep ranges...")
    all_states = np.stack(source.hf_dataset[state_key])
    ep_data_index = source.episode_data_index
    num_episodes = len(ep_data_index["from"])

    keep_ranges = {}  # ep_pos -> [(start, end), ...] (episode-local indices)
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
            keep_ranges[ep_pos] = ranges
            total_kept += sum(end - start for start, end in ranges)

    if total_kept == 0:
        print("ERROR: No frames passed the filter. Try lowering --min_idle_len or --min_non_idle_len.")
        return

    total_removed = total_original - total_kept
    print(f"Filtering summary: {total_original:,} total frames -> {total_kept:,} kept frames "
          f"({total_kept / total_original * 100:.1f}% retained, {total_removed:,} frames removed)")

    # ---- Phase 3: Create output dataset ----
    print(f"Creating output dataset: {args.output_repo_id}")
    output_root = Path(args.root) if args.root else HF_LEROBOT_HOME
    output_path = output_root / args.output_repo_id
    if output_path.exists():
        shutil.rmtree(output_path)

    output = LeRobotDataset.create(
        repo_id=args.output_repo_id,
        fps=source.meta.fps,
        root=args.root,
        robot_type=source.meta.robot_type,
        features=source.meta.features,
        use_videos=len(source.meta.video_keys) > 0,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
    )

    # ---- Phase 4: Write kept frames ----
    print("Writing filtered dataset...")
    frames_written = 0
    episodes_written = 0

    for ep_pos in tqdm(list(keep_ranges.keys()), desc="Writing episodes"):
        ranges = keep_ranges[ep_pos]
        start_idx = ep_data_index["from"][ep_pos].item()

        for r_start, r_end in ranges:
            for local_idx in range(r_start, r_end):
                global_idx = start_idx + local_idx
                item = source[global_idx]

                # Drop auto-generated fields that add_frame / save_episode manage internally
                frame = {}
                for key, value in item.items():
                    if key in DEFAULT_FEATURE_KEYS or key == "task_index":
                        continue
                    frame[key] = value

                output.add_frame(frame)
                frames_written += 1

        output.save_episode()
        episodes_written += 1

    print(f"Done! {total_original:,} total -> {frames_written:,} kept "
          f"({frames_written / total_original * 100:.1f}%) across {episodes_written} episodes.")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
