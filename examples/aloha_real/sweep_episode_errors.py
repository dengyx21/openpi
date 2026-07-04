#!/usr/bin/env python3
"""Sweep inference over a frame range of one episode and report per-frame errors.

Useful for pinpointing which timesteps in an episode the model fails on.
By default, scans the full episode at a coarse stride; use --start/--end to
zoom in on a sub-range.

Example: zoom into the 50%~57% region of episode_57 at every-frame stride:
  uv run python examples/aloha_real/sweep_episode_errors.py \
      --ckpt /home/agilex/checkpoints/clothes_exp3/37500 \
      --episode /home/agilex/data/clothes/all_in_one_v2/episode_57.hdf5 \
      --start-pct 0.50 --end-pct 0.57 --stride 2

Output:
  - per-frame mean|err|, vs stay-still baseline ratio, top-3 worst dims
  - CSV at /tmp/sweep_<episode_name>.csv
  - Detailed per-dim breakdown at the worst frame
  - Optional saved RGB cam_high frame for the worst frame (--save-image)
"""

import argparse
import csv
import pathlib
import time

import h5py
import numpy as np

from openpi_client import image_tools
from openpi.policies import policy_config as _policy_config
from openpi.shared import normalize as _normalize
from openpi.training import config as _config

IMG_H = IMG_W = 224

JOINT_LABELS = [
    "L_j0", "L_j1", "L_j2", "L_j3", "L_j4", "L_j5", "L_grip",
    "R_j0", "R_j1", "R_j2", "R_j3", "R_j4", "R_j5", "R_grip",
]


def load_frame_obs(f: h5py.File, frame: int) -> dict:
    """Build a single-frame observation dict from an open HDF5 handle."""
    qpos = f["observations/qpos"][frame].astype(np.float32)
    imgs = {}
    for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        raw = f[f"observations/images/{cam}"][frame]
        resized = image_tools.resize_with_pad(raw, IMG_H, IMG_W)
        resized = image_tools.convert_to_uint8(resized)
        imgs[cam] = np.transpose(resized, (2, 0, 1))
    return {"state": qpos, "images": imgs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/agilex/checkpoints/clothes_exp3/37500")
    ap.add_argument("--config", default="pi05_clothes")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--prompt", default="fold the clothes")
    ap.add_argument("--start-pct", type=float, default=None,
                    help="Start of sweep as fraction of episode length (e.g. 0.50)")
    ap.add_argument("--end-pct", type=float, default=None,
                    help="End of sweep as fraction of episode length (exclusive)")
    ap.add_argument("--start", type=int, default=None,
                    help="Absolute start frame (overrides --start-pct)")
    ap.add_argument("--end", type=int, default=None,
                    help="Absolute end frame (exclusive, overrides --end-pct)")
    ap.add_argument("--stride", type=int, default=2,
                    help="Frame stride; smaller = more samples but slower")
    ap.add_argument("--norm-stats-subdir", default=None)
    ap.add_argument("--save-image", action="store_true",
                    help="Save cam_high RGB of the worst frame to /tmp/")
    ap.add_argument("--csv-out", default=None,
                    help="Output CSV path (default: /tmp/sweep_<episode>.csv)")
    args = ap.parse_args()

    # ---- locate norm_stats ----
    assets_root = pathlib.Path(args.ckpt) / "assets"
    if args.norm_stats_subdir is not None:
        norm_stats_dir = assets_root / args.norm_stats_subdir
    else:
        candidates = list(assets_root.rglob("norm_stats.json"))
        if not candidates:
            raise FileNotFoundError(f"No norm_stats.json under {assets_root}")
        norm_stats_dir = candidates[0].parent
    print(f"Using norm_stats from: {norm_stats_dir}")
    norm_stats = _normalize.load(norm_stats_dir)

    # ---- load policy ----
    print(f"Loading policy from {args.ckpt} (config={args.config}) ...")
    train_config = _config.get_config(args.config)
    policy = _policy_config.create_trained_policy(
        train_config, args.ckpt, default_prompt=args.prompt, norm_stats=norm_stats,
    )
    action_horizon = train_config.model.action_horizon

    # ---- determine sweep range ----
    with h5py.File(args.episode, "r") as f:
        T = f["observations/qpos"].shape[0]

    if args.start is not None:
        start = max(0, args.start)
    elif args.start_pct is not None:
        start = int(T * args.start_pct)
    else:
        start = 0

    if args.end is not None:
        end = min(T, args.end)
    elif args.end_pct is not None:
        end = int(T * args.end_pct)
    else:
        end = T

    end = min(end, T - action_horizon)  # ensure full GT chunk available
    frames = list(range(start, end, args.stride))
    print(f"Episode length T={T}, sweeping frames {start}..{end} stride {args.stride} "
          f"({len(frames)} samples), action_horizon={action_horizon}")

    # ---- output csv ----
    ep_name = pathlib.Path(args.episode).stem
    csv_path = args.csv_out or f"/tmp/sweep_{ep_name}.csv"

    rows = []
    per_frame_pred_err = []
    per_frame_stay_err = []
    per_frame_perdim_err = []  # (frame, [14])

    # ---- warm-up ----
    with h5py.File(args.episode, "r") as f:
        warm_obs = load_frame_obs(f, frames[0])
    warm_obs["prompt"] = args.prompt
    print("Warming up (JIT/autotune)...")
    t_warm = time.time()
    _ = policy.infer(warm_obs)
    print(f"Warm-up done in {time.time()-t_warm:.1f}s.")

    # ---- sweep ----
    print(f"\n{'frame':>6}  {'pct':>6}  {'pred_err':>9}  {'stay_err':>9}  {'ratio':>6}  worst_dims")
    with h5py.File(args.episode, "r") as f:
        for frame in frames:
            obs = load_frame_obs(f, frame)
            obs["prompt"] = args.prompt
            gt = f["action"][frame:frame + action_horizon].astype(np.float32)
            state = obs["state"]

            t0 = time.time()
            result = policy.infer(obs)
            dt_ms = (time.time() - t0) * 1000
            pred = np.asarray(result["actions"], dtype=np.float32)[:action_horizon]

            H = min(pred.shape[0], gt.shape[0])
            pred, gt_h = pred[:H], gt[:H]
            abs_err = np.abs(pred - gt_h)        # (H, 14)
            perdim = abs_err.mean(0)             # (14,)
            stay = np.tile(state[None, :], (H, 1))
            stay_err = np.abs(stay - gt_h).mean()
            pred_err = abs_err.mean()

            top3 = np.argsort(perdim)[-3:][::-1]
            top3_str = ", ".join(f"{JOINT_LABELS[i]}={perdim[i]:.3f}" for i in top3)

            ratio = pred_err / max(stay_err, 1e-9)
            print(f"{frame:>6}  {frame/T*100:5.1f}%  {pred_err:9.4f}  {stay_err:9.4f}  "
                  f"{ratio:6.2f}  {top3_str}   ({dt_ms:.0f}ms)")

            rows.append({
                "frame": frame,
                "pct": frame / T * 100,
                "pred_err": pred_err,
                "stay_err": stay_err,
                "ratio": ratio,
                **{f"err_{name}": perdim[i] for i, name in enumerate(JOINT_LABELS)},
            })
            per_frame_pred_err.append(pred_err)
            per_frame_stay_err.append(stay_err)
            per_frame_perdim_err.append((frame, perdim, state, gt[0], pred[0]))

    # ---- save CSV ----
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote per-frame errors to: {csv_path}")

    # ---- summary ----
    pred_arr = np.array(per_frame_pred_err)
    stay_arr = np.array(per_frame_stay_err)
    ratio_arr = pred_arr / np.maximum(stay_arr, 1e-9)

    print("\n=== Sweep summary ===")
    print(f"  pred_err: mean={pred_arr.mean():.4f}  median={np.median(pred_arr):.4f}  "
          f"max={pred_arr.max():.4f}")
    print(f"  stay_err: mean={stay_arr.mean():.4f}")
    print(f"  ratio:    mean={ratio_arr.mean():.2f}  median={np.median(ratio_arr):.2f}  "
          f"max={ratio_arr.max():.2f}")

    bad_idx = np.argmax(pred_arr)
    bad_frame, bad_perdim, bad_state, bad_gt0, bad_pred0 = per_frame_perdim_err[bad_idx]
    print(f"\n=== Worst frame: {bad_frame} ({bad_frame/T*100:.1f}%) ===")
    print(f"  pred_err = {pred_arr[bad_idx]:.4f},  stay_err = {stay_arr[bad_idx]:.4f},  "
          f"ratio = {ratio_arr[bad_idx]:.2f}x")
    print(f"  Per-dim mean|err|:")
    order = np.argsort(bad_perdim)[::-1]
    print(f"    {'dim':7s}  mean|err|   gt[t0]    pred[t0]   state[t0]   delta=gt0-state")
    for i in order:
        delta = bad_gt0[i] - bad_state[i]
        print(f"    {JOINT_LABELS[i]:7s}  {bad_perdim[i]:.4f}    "
              f"{bad_gt0[i]:+.4f}   {bad_pred0[i]:+.4f}    {bad_state[i]:+.4f}    {delta:+.4f}")

    # Top 5 worst frames overall
    top5_idx = np.argsort(pred_arr)[-5:][::-1]
    print("\n=== Top 5 worst frames ===")
    print(f"  {'frame':>6}  {'pct':>5}  pred_err  stay_err  ratio  top dims")
    for k in top5_idx:
        fr = rows[k]["frame"]
        top3 = np.argsort(per_frame_perdim_err[k][1])[-3:][::-1]
        top3_str = ", ".join(f"{JOINT_LABELS[i]}={per_frame_perdim_err[k][1][i]:.3f}" for i in top3)
        print(f"  {fr:>6}  {rows[k]['pct']:4.1f}%  {pred_arr[k]:.4f}    {stay_arr[k]:.4f}   "
              f"{ratio_arr[k]:.2f}   {top3_str}")

    # ---- save worst-frame image ----
    if args.save_image:
        import cv2
        with h5py.File(args.episode, "r") as f:
            worst_img = f["observations/images/cam_high"][bad_frame]  # RGB
        out_path = f"/tmp/sweep_{ep_name}_worst_frame{bad_frame}.png"
        cv2.imwrite(out_path, cv2.cvtColor(worst_img, cv2.COLOR_RGB2BGR))
        print(f"\nSaved worst-frame cam_high to: {out_path}")


if __name__ == "__main__":
    main()
