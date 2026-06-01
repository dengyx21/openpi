"""Evaluate per-sample loss using 8 GPUs in parallel.

Usage:
    uv run python scripts/eval_sample_loss.py [--all] [model_spec]

    --all        Load ALL data (skip FILTER_DICT_PATH filtering).
    model_spec   Checkpoint step number (e.g. "100", "300") or "base" for pretrained.

Examples:
    uv run python scripts/eval_sample_loss.py 100          # filtered data, checkpoint 100
    uv run python scripts/eval_sample_loss.py --all 300    # all data, checkpoint 300
    uv run python scripts/eval_sample_loss.py --all base   # all data, base model
"""

import json
import logging
import multiprocessing as mp
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_DIR = Path("/home/dyx/project/openpi")
REPO_ID = "dyx/cube"
FILTER_DICT_PATH = str(PROJECT_DIR / "assets/cube_nonidle_ranges.json")
CONFIG_NAME = "pi05_clothes"
EXP_NAME = "cube_exp1"
NUM_GPUS = 8


def build_filter_mapping(use_all: bool = False) -> list[tuple[int, int]]:
    """Returns list of (episode_index, local_frame) for each dataset index.

    Args:
        use_all: If True, include all frames from all episodes (ignore FILTER_DICT_PATH).
    """
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    source = LeRobotDataset(REPO_ID, delta_timestamps={"action": [0.0]})

    ep_data_index = source.episode_data_index
    hf_dataset = source.hf_dataset

    mapping = []

    if use_all:
        for ep_pos in range(len(ep_data_index["from"])):
            start_idx = ep_data_index["from"][ep_pos].item()
            end_idx = ep_data_index["to"][ep_pos].item()
            episode_index = int(hf_dataset["episode_index"][start_idx].item())
            for dataset_idx in range(start_idx, end_idx):
                local_idx = dataset_idx - start_idx
                mapping.append((episode_index, local_idx))
        logger.info(f"Full mapping (all data): {len(mapping)} frames from {len(ep_data_index['from'])} episodes")
    else:
        with open(FILTER_DICT_PATH) as f:
            filter_dict = json.load(f)

        for ep_pos in range(len(ep_data_index["from"])):
            start_idx = ep_data_index["from"][ep_pos].item()
            episode_index = int(hf_dataset["episode_index"][start_idx].item())
            ranges = filter_dict.get(str(episode_index))
            if ranges is None:
                continue
            for r_start, r_end in ranges:
                for local_idx in range(r_start, r_end):
                    mapping.append((episode_index, local_idx))

        logger.info(f"Filter mapping: {len(mapping)} frames from {len(filter_dict)} episodes")

    return mapping


def worker(gpu_id: int, model_spec: str, all_indices: list[int], filter_mapping: list, result_queue: mp.Queue):
    """Process a shard of dataset indices on a specific GPU.

    model_spec: either a checkpoint step number (e.g. "100") or "base" for the pretrained base model.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    import openpi.models.model as _model
    import openpi.models.pi0_config as pi0_config
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    import openpi.training.config as _config
    import openpi.training.data_loader as _data_loader

    # Load config
    config = _config.get_config(CONFIG_NAME)
    object.__setattr__(config, "exp_name", EXP_NAME)

    # Build dataset
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data_loader.transform_dataset(dataset, data_config)

    # Load model
    model_cfg = pi0_config.Pi0Config(
        dtype="bfloat16",
        action_dim=config.model.action_dim,
        action_horizon=config.model.action_horizon,
        max_token_len=config.model.max_token_len,
        paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
        action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
        pi05=True,
    )
    model = pi0_pytorch.PI0Pytorch(model_cfg).to(device)
    model.eval()

    import safetensors.torch as st
    if model_spec == "base":
        # Try local cache locations (HuggingFace cache may be in different places)
        candidates = [
            "/home/dyx/ocean/huggingface_cache/hub/models--lerobot--pi05_base",
            os.path.expanduser("~/.cache/huggingface/hub/models--lerobot--pi05_base"),
        ]
        base_dir = None
        for c in candidates:
            snap_dir = os.path.join(c, "snapshots")
            if os.path.isdir(snap_dir):
                snaps = sorted(os.listdir(snap_dir))
                if snaps:
                    base_dir = os.path.join(snap_dir, snaps[-1])
                    break
        if base_dir is None:
            from huggingface_hub import snapshot_download
            base_dir = snapshot_download("lerobot/pi05_base")
        st.load_model(model, str(Path(base_dir) / "model.safetensors"))
    else:
        ckpt_dir = config.checkpoint_dir / model_spec
        st.load_model(model, str(ckpt_dir / "model.safetensors"))

    # Evaluate shard — batched inference
    BATCH_SIZE = 16  # per-GPU batch size
    results = []
    indices_buf = []
    samples_buf = []

    def _collate_and_eval():
        """Stack buffered samples into a batch, run forward, return per-sample losses."""
        nonlocal indices_buf, samples_buf
        if not samples_buf:
            return []

        # Collate: merge list of single samples into a batched dict
        def _stack(values):
            """Stack list of scalars / arrays into one tensor."""
            if isinstance(values[0], dict):
                return {k: _stack([v[k] for v in values]) for k in values[0]}
            arrs = [np.asarray(v) for v in values]
            return np.stack(arrs, axis=0)

        batched = _stack(samples_buf)
        for k, v in batched.items():
            if isinstance(v, np.ndarray):
                batched[k] = torch.from_numpy(v).to(device)
            elif isinstance(v, dict):
                batched[k] = {kk: torch.from_numpy(vv).to(device)
                             if isinstance(vv, np.ndarray) else vv
                             for kk, vv in v.items()}

        observation = _model.Observation.from_dict(batched)
        actions = batched["actions"].to(device).float()

        with torch.no_grad():
            loss_tensor = model(observation, actions)  # (B, action_horizon, action_dim)
            per_sample_loss = loss_tensor.reshape(len(samples_buf), -1).mean(dim=1)

        batch_results = []
        for i, idx in enumerate(indices_buf):
            ep, frame = filter_mapping[idx]
            batch_results.append({"episode": ep, "frame": frame, "loss": per_sample_loss[i].item()})

        indices_buf = []
        samples_buf = []
        return batch_results

    pbar = tqdm.tqdm(total=len(all_indices), desc=f"[GPU {gpu_id}]", position=gpu_id)
    for idx in all_indices:
        indices_buf.append(idx)
        samples_buf.append(dataset[idx])
        if len(samples_buf) >= BATCH_SIZE:
            results.extend(_collate_and_eval())
            pbar.update(BATCH_SIZE)
    # Last incomplete batch
    if samples_buf:
        results.extend(_collate_and_eval())
        pbar.update(len(results) - pbar.n)
    pbar.close()

    result_queue.put(results)


def main():
    use_all = "--all" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--all"]
    model_spec = args[0] if args else "base"
    logger.info(f"Model: {model_spec}, GPUs: {NUM_GPUS}, All data: {use_all}")

    # Build filter mapping (CPU only, done once)
    filter_mapping = build_filter_mapping(use_all=use_all)
    total = len(filter_mapping)
    all_indices = list(range(total))

    # Shard across GPUs
    shard_size = (total + NUM_GPUS - 1) // NUM_GPUS
    shards = [all_indices[i * shard_size : (i + 1) * shard_size] for i in range(NUM_GPUS)]
    shards = [s for s in shards if s]  # Remove empty shards
    logger.info(f"Shard sizes: {[len(s) for s in shards]}")

    # Launch workers
    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()
    processes = []
    for gpu_id, shard_indices in enumerate(shards):
        p = mp.Process(target=worker,
                       args=(gpu_id, model_spec, shard_indices, filter_mapping, result_queue))
        p.start()
        processes.append(p)

    # Collect results
    all_results = []
    for _ in processes:
        all_results.extend(result_queue.get())

    for p in processes:
        p.join()

    # ── Report ──
    losses = [r["loss"] for r in all_results]
    logger.info(f"\n{'='*70}")
    logger.info(f"Total samples: {len(all_results)}")
    logger.info(f"Loss — mean={np.mean(losses):.4f}  median={np.median(losses):.4f}  "
                f"min={np.min(losses):.4f}  max={np.max(losses):.4f}  std={np.std(losses):.4f}")

    # Per-episode
    ep_data = defaultdict(list)
    for r in all_results:
        ep_data[r["episode"]].append(r["loss"])
    ep_stats = [(ep, np.mean(ls), np.max(ls), len(ls)) for ep, ls in ep_data.items()]
    ep_stats.sort(key=lambda x: x[1], reverse=True)

    logger.info(f"\nTop-20 episodes by average loss:")
    logger.info(f"{'Ep':<6} {'AvgLoss':<12} {'MaxLoss':<12} {'Frames':<8}")
    for ep, avg, mx, cnt in ep_stats[:20]:
        logger.info(f"{ep:<6} {avg:<12.6f} {mx:<12.6f} {cnt:<8}")

    # Top-50 frames
    all_results.sort(key=lambda x: x["loss"], reverse=True)
    logger.info(f"\nTop-50 highest-loss frames:")
    logger.info(f"{'Rank':<6} {'Ep':<6} {'Frame':<8} {'Loss':<14}")
    for i, r in enumerate(all_results[:50]):
        logger.info(f"{i+1:<6} {r['episode']:<6} {r['frame']:<8} {r['loss']:<14.6f}")

    # Save
    suffix = "_all" if use_all else ""
    out_path = PROJECT_DIR / f"sample_losses_step{model_spec}{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f)
    logger.info(f"\nSaved to {out_path}")

    ep_out = PROJECT_DIR / f"episode_losses_step{model_spec}{suffix}.json"
    with open(ep_out, "w") as f:
        ep_json = {str(ep): {"avg_loss": float(avg), "max_loss": float(mx), "n_frames": cnt}
                   for ep, avg, mx, cnt in ep_stats}
        json.dump(ep_json, f, indent=2)
    logger.info(f"Saved to {ep_out}")


if __name__ == "__main__":
    main()
