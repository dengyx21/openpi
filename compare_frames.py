"""Compare first frames of main camera (cam_high) across adjacent episodes using PyAV."""
import av
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path("/home/dyx/ocean/huggingface_cache/lerobot/dyx/cube")
VIDEO_DIR = DATA_DIR / "videos/chunk-000/observation.images.cam_high"
N = 150


def extract_first_frame(idx: int) -> np.ndarray:
    video_path = VIDEO_DIR / f"episode_{idx:06d}.mp4"
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    for frame in container.decode(stream):
        img = frame.to_ndarray(format="rgb24")  # H x W x C, uint8
        container.close()
        return img.astype(np.uint8)
    container.close()
    raise RuntimeError(f"No frames found in {video_path}")


def compute_metrics(img1: np.ndarray, img2: np.ndarray) -> dict:
    """Compute difference metrics between two images."""
    abs_diff = np.abs(img1.astype(np.float32) - img2.astype(np.float32))
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)

    # Within-threshold similarity ratios
    similar_5 = np.mean(abs_diff.max(axis=2) < 5)
    similar_10 = np.mean(abs_diff.max(axis=2) < 10)
    similar_20 = np.mean(abs_diff.max(axis=2) < 20)

    return {
        "mse": mse,
        "mean_abs_diff": np.mean(abs_diff),
        "max_abs_diff": np.max(abs_diff),
        "pct_similar_5": similar_5 * 100,
        "pct_similar_10": similar_10 * 100,
        "pct_similar_20": similar_20 * 100,
    }


def main():
    print(f"Loading first frames from {N} episodes...")
    frames = []
    for i in range(N):
        frame = extract_first_frame(i)
        frames.append(frame)
        if (i + 1) % 30 == 0:
            print(f"  Loaded {i + 1}/{N}")
    print(f"Done. Frame shape: {frames[0].shape}, dtype: {frames[0].dtype}")

    # Compare adjacent pairs
    print("\n--- Adjacent Episode Comparison (i vs i+1) ---")
    metrics_list = []
    metric_names = ["mse", "mean_abs_diff", "max_abs_diff",
                    "pct_similar_5", "pct_similar_10", "pct_similar_20"]

    for i in range(N - 1):
        m = compute_metrics(frames[i], frames[i + 1])
        m["pair"] = f"{i:03d}→{i+1:03d}"
        metrics_list.append(m)

    # Aggregate stats
    print(f"\n{'='*70}")
    print(f"Statistics over {len(metrics_list)} adjacent pairs:")
    print(f"{'='*70}")
    for name in metric_names:
        vals = [m[name] for m in metrics_list]
        print(f"\n{name}:")
        print(f"  Mean: {np.mean(vals):.4f}   Median: {np.median(vals):.4f}")
        print(f"  Min:  {np.min(vals):.4f}   Max: {np.max(vals):.4f}")
        print(f"  Std:  {np.std(vals):.4f}")

    # Top 5 most similar pairs
    print(f"\n{'='*70}")
    print("Top 5 MOST similar adjacent pairs (lowest MSE):")
    by_mse = sorted(metrics_list, key=lambda x: x["mse"])
    for m in by_mse[:5]:
        print(f"  {m['pair']}: MSE={m['mse']:.2f}, mean_abs_diff={m['mean_abs_diff']:.2f}, sim@10={m['pct_similar_10']:.1f}%")

    # Top 5 most different pairs
    print(f"\nTop 5 MOST different adjacent pairs (highest MSE):")
    for m in by_mse[-5:]:
        print(f"  {m['pair']}: MSE={m['mse']:.2f}, mean_abs_diff={m['mean_abs_diff']:.2f}, sim@10={m['pct_similar_10']:.1f}%")

    # Baseline: random non-adjacent pairs
    print(f"\n{'='*70}")
    print("Baseline: Random non-adjacent pair comparisons (100 samples):")
    rng = np.random.RandomState(42)
    rand_pairs = []
    for _ in range(100):
        a, b = rng.choice(N, size=2, replace=False)
        rand_pairs.append(compute_metrics(frames[a], frames[b]))
    for name in metric_names:
        vals = [m[name] for m in rand_pairs]
        print(f"  {name}: mean={np.mean(vals):.4f}, median={np.median(vals):.4f}")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    pairs_x = list(range(N - 1))

    ax = axes[0, 0]
    mse_vals = [m["mse"] for m in metrics_list]
    ax.plot(pairs_x, mse_vals, "b-", alpha=0.7, linewidth=0.8)
    ax.axhline(np.mean(mse_vals), color="r", linestyle="--", label=f'mean={np.mean(mse_vals):.1f}')
    ax.set_xlabel("Adjacent pair index")
    ax.set_ylabel("MSE")
    ax.set_title("MSE between adjacent episode first frames")
    ax.legend()

    ax = axes[0, 1]
    mad_vals = [m["mean_abs_diff"] for m in metrics_list]
    ax.plot(pairs_x, mad_vals, "g-", alpha=0.7, linewidth=0.8)
    ax.axhline(np.mean(mad_vals), color="r", linestyle="--", label=f'mean={np.mean(mad_vals):.1f}')
    ax.set_xlabel("Adjacent pair index")
    ax.set_ylabel("Mean Abs Diff")
    ax.set_title("Mean Absolute Difference")
    ax.legend()

    ax = axes[1, 0]
    sim10_vals = [m["pct_similar_10"] for m in metrics_list]
    ax.plot(pairs_x, sim10_vals, "c-", alpha=0.7, linewidth=0.8)
    ax.axhline(np.mean(sim10_vals), color="r", linestyle="--", label=f'mean={np.mean(sim10_vals):.1f}%')
    ax.set_xlabel("Adjacent pair index")
    ax.set_ylabel("% Similar (Δ<10)")
    ax.set_title("Percentage of Pixels with <10 intensity difference")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(mse_vals, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(np.mean(mse_vals), color="r", linestyle="--", label=f'mean={np.mean(mse_vals):.1f}')
    ax.set_xlabel("MSE")
    ax.set_ylabel("Frequency")
    ax.set_title("MSE Distribution (adjacent pairs)")
    ax.legend()

    plt.tight_layout()
    out_path = Path("/home/dyx/project/openpi/frame_comparison.png")
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")

    # Save raw data
    csv_path = Path("/home/dyx/project/openpi/frame_comparison.csv")
    with open(csv_path, "w") as f:
        header = "pair," + ",".join(metric_names)
        f.write(header + "\n")
        for m in metrics_list:
            line = m["pair"] + "," + ",".join(f"{m[name]:.4f}" for name in metric_names)
            f.write(line + "\n")
    print(f"Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
