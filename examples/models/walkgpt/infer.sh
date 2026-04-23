# WalkGPT inference example
# Replace the placeholder paths before running.

MODEL_PATH=${MODEL_PATH:-/path/to/walkgpt-base}
ADAPTER_PATH=${ADAPTER_PATH:-/path/to/checkpoint}
SAM_CKPT=${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}

CUDA_VISIBLE_DEVICES=0 \
swift infer \
    --model "$MODEL_PATH" \
    --model_type walkgpt \
    --template walkgpt_v1 \
    --adapters "$ADAPTER_PATH" \
    --infer_backend transformers \
    --stream true \
    --max_new_tokens 256 \
    --temperature 0 \
    --model_kwargs '{"vision_pretrained":"'"$SAM_CKPT"'","seg_token_num":1,"image_feature_scale_num":2,"use_mm_start_end":true,"backend_type":"llava"}'
