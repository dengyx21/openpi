uv run --no-sync scripts/convert_aloha_data_to_lerobot.py \
    --raw-dir /home/dyx/ocean/huggingface_cache/hub/datasets--dengyixuan--cube \
    --repo-id dyx/cube \
    --task "move the cube from top right to bottom left of the black area"  \
    --resume 
    # --dataset-config.decode-workers 48 \
    # --dataset-config.decode-chunk-size 256 \
    # --dataset-config.image-writer-processes 24 \
    # --dataset-config.image-writer-threads 4