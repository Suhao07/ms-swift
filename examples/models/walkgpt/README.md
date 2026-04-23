# WalkGPT Quick Start

This folder contains the minimal commands to run WalkGPT through ms-swift.
Set the paths once, then run SFT, inference, evaluation, and the smoke test.

## Required variables

```bash
export MODEL_PATH=/path/to/walkgpt-base
export DATASET=/path/to/train.jsonl
export ADAPTER_PATH=/path/to/checkpoint
export SAM_CKPT=/path/to/sam_vit_h_4b8939.pth
```

## SFT

```bash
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
```

## Inference

```bash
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
```

## Evaluation

```bash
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
```

## Smoke test

```bash
cd external/ms-swift
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
pytest tests/models/test_walkgpt_smoke.py -q
```
