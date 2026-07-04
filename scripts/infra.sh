python3 examples/aloha_real/agilex_inference_client.py --max-arm-vel 0.04   --max-interp-steps 8 --action-horizon 16   --inference-mode streaming   --prompt "move the cube from top right to bottom left of the black area"   --max-hz 30 --smooth-alpha 0.4 --decay-lambda 0.2 --max-steps 10
python3 examples/aloha_real/agilex_inference_client.py --max-arm-vel 0.04   --action-horizon 16   --inference-mode blocking   --prompt "move the cube from top right to bottom left of the black area"   --max-hz 30 --smooth-alpha 0.4  --max-steps 10

python3 examples/aloha_real/agilex_inference_client.py \
    --inference-mode bezier \
    --bezier-steps 5 --bezier-sigma 0.4 \
    --action-horizon 16 --max-hz 30 \
    --prompt "move the cube from top right to bottom left of the black area" \
    --max-arm-vel 0.04 --max-steps 1000