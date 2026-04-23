# WalkGPT evaluation example
# Replace the placeholder paths before running.

MODEL_PATH=${MODEL_PATH:-/path/to/walkgpt-base}
SAM_CKPT=${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}

CUDA_VISIBLE_DEVICES=0 \
swift eval \
    --model "$MODEL_PATH" \
    --model_type walkgpt \
    --template walkgpt_v1 \
    --infer_backend transformers \
    --eval_backend VLMEvalKit \
    --eval_dataset realWorldQA \
    --eval_limit 10 \
    --eval_num_proc 1 \
    --eval_generation_config '{"max_new_tokens":128,"temperature":0}' \
    --model_kwargs '{"vision_pretrained":"'"$SAM_CKPT"'","seg_token_num":1,"image_feature_scale_num":2,"use_mm_start_end":true,"backend_type":"llava"}'
