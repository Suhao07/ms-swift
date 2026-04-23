# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Union

from transformers import AutoTokenizer, PretrainedConfig, PreTrainedModel

from swift.template import TemplateType
from ..constant import MLLMModelType
from ..model_arch import ModelArch
from ..model_meta import Model, ModelGroup, ModelMeta
from ..register import ModelLoader, register_model


class WalkGPTLoader(ModelLoader):

    @staticmethod
    def _ensure_walkgpt_tokens(tokenizer, *, seg_token_num: int, image_feature_scale_num: int,
                               use_mm_start_end: bool) -> Union[int, list[int]]:
        total_seg_tokens = max(int(seg_token_num), 1) * max(int(image_feature_scale_num), 1)
        if total_seg_tokens == 1:
            tokenizer.add_tokens(['[SEG]'])
            seg_token_idx = tokenizer.convert_tokens_to_ids('[SEG]')
        else:
            seg_tokens = [f'[SEG{i}]' for i in range(total_seg_tokens)]
            tokenizer.add_tokens(seg_tokens)
            seg_token_idx = [tokenizer.convert_tokens_to_ids(token) for token in seg_tokens]

        tokenizer.add_tokens([
            '[p]',
            '[/p]',
            '[distance]',
            '[/distance]',
            '[assessment]',
            '[/assessment]',
        ])

        if use_mm_start_end:
            from model.llava_walkgpt.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
            tokenizer.add_special_tokens({'additional_special_tokens': [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN]})

        if tokenizer.pad_token is None:
            if tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
            elif tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token

        return seg_token_idx

    def get_config(self, model_dir: str):
        from model.llava_walkgpt.model.language_model.llava_llama import LlavaConfig

        self.auto_config_cls = LlavaConfig
        return super().get_config(model_dir)

    def get_processor(self, model_dir: str, config: PretrainedConfig):
        self.auto_tokenizer_cls = AutoTokenizer
        tokenizer = super().get_processor(model_dir, config)
        model_kwargs = self.model_kwargs or {}
        self._ensure_walkgpt_tokens(
            tokenizer,
            seg_token_num=model_kwargs.get('seg_token_num', 1),
            image_feature_scale_num=model_kwargs.get('image_feature_scale_num', 1),
            use_mm_start_end=model_kwargs.get('use_mm_start_end', True),
        )
        return tokenizer

    def get_model(self, model_dir: str, config, processor, model_kwargs) -> PreTrainedModel:
        from model.walkgpt import walkgptForCausalLM

        tokenizer = self._get_tokenizer(processor)
        if tokenizer is None:
            raise ValueError('WalkGPT requires a tokenizer/processor before loading the model.')

        model_kwargs = dict(model_kwargs or {})
        model_kwargs.setdefault('backend_type', 'llava')
        model_kwargs.setdefault('use_mm_start_end', True)
        model_kwargs.setdefault('tokenizer', tokenizer)

        if 'seg_token_idx' not in model_kwargs:
            model_kwargs['seg_token_idx'] = self._ensure_walkgpt_tokens(
                tokenizer,
                seg_token_num=model_kwargs.get('seg_token_num', 1),
                image_feature_scale_num=model_kwargs.get('image_feature_scale_num', 1),
                use_mm_start_end=model_kwargs.get('use_mm_start_end', True),
            )

        self.auto_model_cls = walkgptForCausalLM
        model = super().get_model(model_dir, config, processor, model_kwargs)
        model.resize_token_embeddings(len(tokenizer))
        return model


register_model(
    ModelMeta(
        MLLMModelType.walkgpt,
        [
            ModelGroup([
                Model('walkgpt', model_path='walkgpt'),
            ], template=TemplateType.walkgpt_v1, tags=['vision', 'segmentation']),
        ],
        WalkGPTLoader,
        template=TemplateType.walkgpt_v1,
        architectures=['walkgptForCausalLM'],
        model_arch=ModelArch.llava_llama,
        requires=['transformers>=4.36'],
        tags=['vision', 'segmentation'],
    ))