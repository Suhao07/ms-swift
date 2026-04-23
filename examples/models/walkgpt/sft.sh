# WalkGPT SFT example
# Replace the placeholder paths before running.

MODEL_PATH=${MODEL_PATH:-/path/to/walkgpt-base}
DATASET=${DATASET:-/path/to/train.jsonl}
SAM_CKPT=${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}

CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model "$MODEL_PATH" \
    --model_type walkgpt \
    --template walkgpt_v1 \
    --dataset "$DATASET" \
    --split_dataset_ratio 0.01 \
    --tuner_type lora \
    --target_modules all-linear \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --output_dir output/walkgpt-sft \
    --model_kwargs '{"vision_pretrained":"'"$SAM_CKPT"'","seg_token_num":1,"image_feature_scale_num":2,"use_mm_start_end":true,"backend_type":"llava"}'
