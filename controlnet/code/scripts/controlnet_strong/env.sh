# Source from /root/creative_gen before any controlnet_strong command.
export PYTHONPATH="/root/creative_gen:/root/creative_gen/outputs/controlnet-canny/deps:/root/creative_gen/scripts/controlnet_canny:/root/creative_gen/scripts/controlnet_strong"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PY=/root/miniconda3/bin/python
export RUN=/root/creative_gen/outputs/controlnet-strong
