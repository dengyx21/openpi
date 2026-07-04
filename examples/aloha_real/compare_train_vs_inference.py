#!/usr/bin/env python3
"""Offline comparison: training-data ground-truth action vs. local-checkpoint prediction.

Loads a trained checkpoint directly (no websocket server needed) and a frame from
an HDF5 training episode, then prints a side-by-side comparison of the recorded
ground-truth action chunk vs. the model's prediction.

Default usage (current best checkpoint):
  uv run python examples/aloha_real/compare_train_vs_inference.py

Custom checkpoint / frame:
  uv run python examples/aloha_real/compare_train_vs_inference.py \
      --ckpt /home/agilex/checkpoints/clothes_exp2/1200 \
      --episode /home/agilex/data/clothes/all_in_one_v2/episode_0.hdf5 \
      --frame 200 \
      --config pi05_clothes
"""

import argparse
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


def load_frame(episode_path: str, frame: int, action_horizon: int) -> dict:
    with h5py.File(episode_path, "r") as f:
        T = f["observations/qpos"].shape[0]
        if frame >= T:
            raise IndexError(f"frame {frame} >= episode length {T}")
        qpos = f["observations/qpos"][frame].astype(np.float32)
        end = min(frame + action_horizon, T)
        gt = f["action"][frame:end].astype(np.float32)

        imgs = {}
        for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            raw = f[f"observations/images/{cam}"][frame]  # (H, W, 3) uint8 RGB
            resized = image_tools.resize_with_pad(raw, IMG_H, IMG_W)
            resized = image_tools.convert_to_uint8(resized)
            chw = np.transpose(resized, (2, 0, 1))  # (3, H, W)
            imgs[cam] = chw

    return {"state": qpos, "images": imgs, "gt_actions": gt, "T": T}


def print_chunk(label: str, chunk: np.ndarray):
    print(f"\n{label}  (shape={chunk.shape}):")
    for t in range(chunk.shape[0]):
        row = " ".join(f"{v:+7.4f}" for v in chunk[t])
        print(f"  t+{t}: [{row}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/agilex/checkpoints/clothes_exp3/37500",
                    help="Local checkpoint directory (containing model.safetensors and assets/)")
    ap.add_argument("--config", default="pi05_clothes",
                    help="Train config name (must match the checkpoint)")
    ap.add_argument("--episode", default="/home/agilex/data/clothes/all_in_one_v2/episode_0.hdf5")
    ap.add_argument("--frame", type=int, default=200)
    ap.add_argument("--prompt", default="fold the clothes")
    ap.add_argument("--norm-stats-subdir", default=None,
                    help="Subdir under <ckpt>/assets containing norm_stats.json. "
                         "Auto-detected if not given.")
    args = ap.parse_args()

    # Locate norm_stats in the checkpoint (training may have used a different asset_id
    # than the config's static asset_id; e.g., dyx/clothes vs. trossen).
    import pathlib as _pl
    assets_root = _pl.Path(args.ckpt) / "assets"
    if args.norm_stats_subdir is not None:
        norm_stats_dir = assets_root / args.norm_stats_subdir
    else:
        candidates = list(assets_root.rglob("norm_stats.json"))
        if not candidates:
            raise FileNotFoundError(f"No norm_stats.json found under {assets_root}")
        norm_stats_dir = candidates[0].parent
    print(f"Using norm_stats from: {norm_stats_dir}")
    norm_stats = _normalize.load(norm_stats_dir)

    # Load policy locally (no websocket server).
    print(f"Loading policy from {args.ckpt} (config={args.config}) ...")
    train_config = _config.get_config(args.config)
    policy = _policy_config.create_trained_policy(
        train_config, args.ckpt, default_prompt=args.prompt, norm_stats=norm_stats,
    )
    print("Policy loaded. metadata:", policy.metadata)

    action_horizon = train_config.model.action_horizon
    frame_data = load_frame(args.episode, args.frame, action_horizon)
    state = frame_data["state"]
    gt = frame_data["gt_actions"]
    images = frame_data["images"]

    print(f"\nEpisode length: {frame_data['T']}, frame: {args.frame}, action_horizon: {action_horizon}")
    print(f"State (qpos) [Piper raw, 14-D]:")
    print(f"  {state.tolist()}")
    print(f"GT action[frame] gripper L/R: {gt[0, 6]:.4f} / {gt[0, 13]:.4f} m")

    obs = {
        "state": state.astype(np.float32),
        "images": images,
        "prompt": args.prompt,
    }
    # Warm-up call (first JIT compile is ~slow, ignore it for timing).
    _ = policy.infer(obs)
    t0 = time.time()
    result = policy.infer(obs)
    dt = (time.time() - t0) * 1000
    pred = np.asarray(result["actions"], dtype=np.float32)
    print(f"\nInference time (warm): {dt:.1f} ms")
    print(f"Predicted action chunk shape: {pred.shape}")

    H = min(pred.shape[0], gt.shape[0])
    pred = pred[:H]
    gt = gt[:H]

    print_chunk("=== Ground-truth (recorded) ===", gt)
    print_chunk("=== Model prediction ===", pred)

    diff = pred - gt
    print_chunk("=== diff = pred - gt ===", diff)

    abs_err = np.abs(diff)
    print("\nPer-dim error summary across the chunk:")
    print(f"  {'dim':7s}  mean|err|  max|err|   gt[t0]   pred[t0]   gt_range")
    for i, name in enumerate(JOINT_LABELS):
        gt_range = gt[:, i].max() - gt[:, i].min()
        print(f"  {name:7s}  {abs_err[:, i].mean():.4f}    {abs_err[:, i].max():.4f}   "
              f"{gt[0, i]:+.4f}   {pred[0, i]:+.4f}    {gt_range:.4f}")

    # Baselines for context.
    stay = np.tile(state[None, :], (H, 1))
    stay_err = np.abs(stay - gt).mean()
    pred_err = abs_err.mean()
    last_gt = np.tile(gt[-1:][None, 0], (H, 1))
    last_err = np.abs(last_gt - gt).mean()  # cheating "oracle constant = final GT"

    print("\nOverall mean |err| comparison:")
    print(f"  model prediction          : {pred_err:.4f}")
    print(f"  baseline 'stay still'     : {stay_err:.4f}")
    print(f"  baseline 'oracle constant': {last_err:.4f}  (uses GT[final], for reference)")

    if pred_err < stay_err:
        print("  => model BEATS stay-still baseline. Good sign.")
    else:
        ratio = pred_err / max(stay_err, 1e-9)
        print(f"  => model is {ratio:.1f}x WORSE than stay-still. Likely under-trained "
              "or distribution mismatch.")


if __name__ == "__main__":
    main()


# /home/agilex/openpi/.venv/bin/python /home/agilex/openpi/examples/aloha_real/compare_train_vs_inference.py 2>&1 | tail -90