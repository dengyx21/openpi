#!/usr/bin/env python3
"""
Convert a 30Hz LeRobot dataset to 10Hz by subsampling every 3rd frame
and applying existing idle-frame filtering.

What this does:
  1. Reads the 30Hz parquet files, keeps every 3rd frame that falls within
     the non-idle ranges defined in the filter JSON.
  2. Re-encodes the corresponding videos at 10Hz, keeping only the selected frames.
  3. Updates all metadata (info.json, episodes.jsonl, episodes_stats.jsonl).

Usage:
    uv run scripts/convert_30hz_to_10hz.py \
        --src_root /mnt/ocean/dyx/huggingface_cache/lerobot/dyx/cube \
        --dst_root /mnt/ocean/dyx/huggingface_cache/lerobot/dyx/cube_10Hz \
        --filter_dict assets/cube_nonidle_ranges.json
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Camera keys (video subdirectories) ──────────────────────────────────────
CAMERA_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]

# ── Statistics keys to track (matching episodes_stats.jsonl format) ─────────
STAT_KEYS = [
    "observation.state",
    "action",
    "observation.velocity",
    "observation.effort",
]


def compute_keep_indices(episode_length: int, filter_ranges: list) -> list:
    """Return sorted list of 30Hz local frame indices to keep.

    Keeps every 3rd frame (0, 3, 6, ...) that falls inside at least one
    [start, end) range from the filter dict.
    """
    valid = set()
    for start, end in filter_ranges:
        valid.update(range(start, end))
    return sorted(i for i in range(0, episode_length, 3) if i in valid)


def convert_parquet(
    src_path: Path,
    dst_path: Path,
    keep_indices: list,
    new_frame_indices: list,
    new_global_indices: list,
):
    """Read parquet, select rows, update indices, write new parquet."""
    table = pq.read_table(str(src_path))
    selected = table.take(keep_indices)

    # Update index columns to reflect the new 10Hz dataset
    col_idxs = list(range(len(keep_indices)))

    # Build new columns dict, replacing index/frame_index
    new_cols = {}
    for col_name in selected.column_names:
        if col_name == "index":
            new_cols[col_name] = pa.array(new_global_indices, type=pa.int64())
        elif col_name == "frame_index":
            new_cols[col_name] = pa.array(new_frame_indices, type=pa.int64())
        else:
            new_cols[col_name] = selected.column(col_name)

    new_table = pa.table(new_cols)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, str(dst_path))


def _get_ffmpeg() -> str:
    """Return path to ffmpeg binary (prefer imageio-ffmpeg bundled one)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def convert_video(src_path: Path, dst_path: Path, keep_indices: list, fps: int = 10):
    """Extract selected frames from src video and re-encode at *fps* using ffmpeg."""
    if not keep_indices:
        logger.warning(f"No frames to keep for {src_path.name}, skipping video.")
        return

    # Build ffmpeg select filter from contiguous ranges within keep_indices
    ranges = []
    range_start = keep_indices[0]
    range_end = keep_indices[0]
    for i in keep_indices[1:]:
        if i == range_end + 3:  # adjacent in 3:1 subsample (i.e., next kept frame)
            range_end = i
        else:
            ranges.append((range_start, range_end))
            range_start = i
            range_end = i
    ranges.append((range_start, range_end))

    # Build select expression: between(n,start,end)*not(mod(n,3)) for each segment
    select_parts = []
    for start, end in ranges:
        select_parts.append(f"between(n,{start},{end})*not(mod(n,3))")
    select_expr = "+".join(select_parts)

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        _get_ffmpeg(),
        "-y", "-loglevel", "error",
        "-i", str(src_path),
        "-vf", f"select='{select_expr}',setpts=N/({fps}*TB)",
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(dst_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Failed to convert {src_path.name}: {result.stderr.strip()}")


def compute_episode_stats(ep_states: np.ndarray, ep_actions: np.ndarray,
                          ep_velocities: np.ndarray, ep_efforts: np.ndarray) -> dict:
    """Compute per-episode statistics matching LeRobot episodes_stats.jsonl format."""
    arrays = {
        "observation.state": ep_states,
        "action": ep_actions,
        "observation.velocity": ep_velocities,
        "observation.effort": ep_efforts,
    }
    stats = {}
    for key in STAT_KEYS:
        arr = arrays.get(key)
        if arr is not None and len(arr) > 0:
            stats[key] = {
                "min": arr.min(axis=0).tolist(),
                "max": arr.max(axis=0).tolist(),
                "mean": arr.mean(axis=0).tolist(),
                "std": arr.std(axis=0).tolist(),
                "count": [len(arr)],
            }
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Convert 30Hz LeRobot dataset to 10Hz"
    )
    parser.add_argument(
        "--src_root", required=True,
        help="Path to the source 30Hz dataset (e.g., .../dyx/cube)"
    )
    parser.add_argument(
        "--dst_root", required=True,
        help="Path for the output 10Hz dataset (e.g., .../dyx/cube_10Hz)"
    )
    parser.add_argument(
        "--filter_dict", required=True,
        help="Path to the idle-filter JSON (e.g., assets/cube_nonidle_ranges.json)"
    )
    parser.add_argument(
        "--video_workers", type=int, default=4,
        help="Number of parallel video conversion threads (default: 4)"
    )
    parser.add_argument(
        "--skip_videos", action="store_true",
        help="Skip video conversion (only process parquet + metadata)"
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print what would be done without actually converting"
    )
    args = parser.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    filter_dict_path = Path(args.filter_dict)

    if not src_root.is_dir():
        logger.error(f"Source directory not found: {src_root}")
        sys.exit(1)
    if not filter_dict_path.is_file():
        logger.error(f"Filter dict not found: {filter_dict_path}")
        sys.exit(1)

    # ── Load filter dict ────────────────────────────────────────────────
    with open(filter_dict_path) as f:
        filter_dict = json.load(f)
    logger.info(f"Loaded filter dict with {len(filter_dict)} episodes.")

    # ── Discover source parquet files ────────────────────────────────────
    src_data_dir = src_root / "data" / "chunk-000"
    parquet_files = sorted(src_data_dir.glob("episode_*.parquet"))
    logger.info(f"Found {len(parquet_files)} source parquet files.")

    # ── Phase 1: Plan which frames to keep per episode ───────────────────
    # Per episode: (src_parquet, keep_indices_30hz, episode_index)
    plan = []  # list of dicts
    total_src_frames = 0
    total_dst_frames = 0
    skipped_episodes = []

    for pq_path in tqdm(parquet_files, desc="Planning frames"):
        table = pq.read_table(str(pq_path))
        ep_idx_col = table.column("episode_index")
        ep_index = int(ep_idx_col[0].as_py())
        ep_len = len(table)

        ranges = filter_dict.get(str(ep_index))
        if ranges is None:
            skipped_episodes.append(ep_index)
            continue

        keep_30hz = compute_keep_indices(ep_len, ranges)
        if not keep_30hz:
            skipped_episodes.append(ep_index)
            continue

        plan.append({
            "src_parquet": pq_path,
            "episode_index": ep_index,
            "keep_30hz": keep_30hz,
            "num_frames_10hz": len(keep_30hz),
            "ep_len_30hz": ep_len,
        })
        total_src_frames += ep_len
        total_dst_frames += len(keep_30hz)

    logger.info(
        f"Plan: {len(plan)} episodes with data, "
        f"{len(skipped_episodes)} skipped, "
        f"{total_src_frames:,} → {total_dst_frames:,} frames "
        f"({total_dst_frames / max(total_src_frames, 1) * 100:.1f}% retained)"
    )

    if args.dry_run:
        logger.info("Dry run — exiting without changes.")
        return

    if total_dst_frames == 0:
        logger.error("No frames would remain after conversion. Aborting.")
        sys.exit(1)

    # ── Create output directory structure ────────────────────────────────
    dst_data_dir = dst_root / "data" / "chunk-000"
    dst_video_base = dst_root / "videos" / "chunk-000"
    dst_meta_dir = dst_root / "meta"
    dst_data_dir.mkdir(parents=True, exist_ok=True)
    dst_meta_dir.mkdir(parents=True, exist_ok=True)

    # ── Phase 2: Convert parquet files (remap to sequential 0..N-1) ─────
    global_idx = 0
    episodes_meta = []       # for episodes.jsonl
    episodes_stats = []      # for episodes_stats.jsonl
    episode_plan_map = {}    # new_ep_idx -> plan entry (for video phase)

    for new_ep_idx, entry in enumerate(tqdm(plan, desc="Converting parquet")):
        old_ep_idx = entry["episode_index"]
        keep_30hz = entry["keep_30hz"]
        num_frames = entry["num_frames_10hz"]

        # Generate new indices
        new_frame_indices = list(range(num_frames))
        new_global_indices = list(range(global_idx, global_idx + num_frames))

        # Use sequential episode index (0..N-1) for the 10Hz dataset
        dst_pq = dst_data_dir / f"episode_{new_ep_idx:06d}.parquet"
        convert_parquet(
            entry["src_parquet"], dst_pq,
            keep_30hz, new_frame_indices, new_global_indices,
        )

        # Patch episode_index + regenerate timestamps at 10Hz spacing
        table = pq.read_table(str(dst_pq))
        new_cols = {}
        for col_name in table.column_names:
            if col_name == "episode_index":
                new_cols[col_name] = pa.array([new_ep_idx] * len(table), type=pa.int64())
            elif col_name == "timestamp":
                # Regenerate timestamps at 10Hz: 0, 0.1, 0.2, ... seconds
                new_cols[col_name] = pa.array(
                    [i * 0.1 for i in range(num_frames)], type=pa.float32()
                )
            else:
                new_cols[col_name] = table.column(col_name)
        patched = pa.table(new_cols)
        pq.write_table(patched, str(dst_pq))

        # Read selected data for statistics
        ep_states = np.stack(patched.column("observation.state").to_pylist())
        ep_actions = np.stack(patched.column("action").to_pylist())
        ep_velocities = np.stack(patched.column("observation.velocity").to_pylist())
        ep_efforts = np.stack(patched.column("observation.effort").to_pylist())

        # Per-episode stats
        stats = compute_episode_stats(ep_states, ep_actions, ep_velocities, ep_efforts)
        episodes_stats.append({"episode_index": new_ep_idx, "stats": stats})

        # Episode metadata (task from source)
        src_table = pq.read_table(str(entry["src_parquet"]))
        task_idx = int(src_table.column("task_index")[0].as_py())
        episodes_meta.append({
            "episode_index": new_ep_idx,
            "tasks": [],  # filled from tasks.jsonl
            "length": num_frames,
            "task_index": task_idx,
        })

        episode_plan_map[new_ep_idx] = entry
        global_idx += num_frames

    total_dst_frames = global_idx
    logger.info(f"Parquet conversion done: {total_dst_frames:,} total frames in {len(plan)} episodes.")

    # ── Phase 3: Convert videos ─────────────────────────────────────────
    if not args.skip_videos:
        # Build video conversion tasks (source uses old index, dest uses new index)
        video_tasks = []
        for cam_key in CAMERA_KEYS:
            src_cam_dir = src_root / "videos" / "chunk-000" / cam_key
            dst_cam_dir = dst_video_base / cam_key
            dst_cam_dir.mkdir(parents=True, exist_ok=True)

            for new_ep_idx, entry in episode_plan_map.items():
                old_ep_idx = entry["episode_index"]
                src_video = src_cam_dir / f"episode_{old_ep_idx:06d}.mp4"
                dst_video = dst_cam_dir / f"episode_{new_ep_idx:06d}.mp4"
                if src_video.exists():
                    video_tasks.append((src_video, dst_video, entry["keep_30hz"]))

        logger.info(f"Converting {len(video_tasks)} videos with {args.video_workers} workers...")

        video_start = time.time()
        with ThreadPoolExecutor(max_workers=args.video_workers) as executor:
            futures = {
                executor.submit(convert_video, src, dst, indices): (src.name, dst)
                for src, dst, indices in video_tasks
            }
            with tqdm(total=len(futures), desc="Converting videos") as pbar:
                for future in as_completed(futures):
                    src_name, dst_path = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        logger.error(f"Failed to convert {src_name}: {e}")
                    pbar.update(1)

        video_elapsed = time.time() - video_start
        logger.info(f"Video conversion done in {video_elapsed:.1f}s "
                     f"({len(video_tasks) / video_elapsed:.1f} videos/s)")
    else:
        logger.info("Skipping video conversion (--skip_videos).")

    # ── Phase 4: Update metadata ────────────────────────────────────────
    # Load source metadata
    src_meta_dir = src_root / "meta"
    with open(src_meta_dir / "info.json") as f:
        info = json.load(f)
    with open(src_meta_dir / "tasks.jsonl") as f:
        tasks = [json.loads(line) for line in f]

    # Build task lookup
    task_map = {t["task_index"]: t["task"] for t in tasks}

    # Fill task names in episodes_meta
    for ep in episodes_meta:
        ep["tasks"] = [task_map.get(ep["task_index"], "")]

    # Update info.json
    info["fps"] = 10
    info["total_frames"] = total_dst_frames
    info["total_episodes"] = len(plan)
    info["total_videos"] = len(plan) * len(CAMERA_KEYS)
    info["splits"] = {"train": f"0:{len(plan)}"}

    with open(dst_meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    # Write episodes.jsonl
    with open(dst_meta_dir / "episodes.jsonl", "w") as f:
        for ep in episodes_meta:
            f.write(json.dumps(ep) + "\n")

    # Write episodes_stats.jsonl
    with open(dst_meta_dir / "episodes_stats.jsonl", "w") as f:
        for stat in episodes_stats:
            f.write(json.dumps(stat) + "\n")

    # Copy tasks.jsonl
    shutil.copy2(src_meta_dir / "tasks.jsonl", dst_meta_dir / "tasks.jsonl")

    logger.info(f"Metadata written to {dst_meta_dir}")

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Conversion Summary")
    print("=" * 60)
    print(f"  Source:        {src_root}")
    print(f"  Destination:   {dst_root}")
    print(f"  Episodes:      {len(plan)} ({len(skipped_episodes)} skipped)")
    print(f"  Frames:        {total_src_frames:,} → {total_dst_frames:,}")
    print(f"  FPS:           30 → 10")
    print(f"  Videos:        {'✓' if not args.skip_videos else '✗ (skipped)'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
