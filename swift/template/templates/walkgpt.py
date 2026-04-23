# Copyright (c) ModelScope Contributors. All rights reserved.
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from ..base import Template
from ..constant import MLLMTemplateType
from ..register import TemplateMeta, register_template
from ..template_inputs import StdTemplateInputs
from ..utils import Context, Prompt


@dataclass
class WalkGPTTemplateMeta(TemplateMeta):
    prefix: Prompt = field(default_factory=lambda: ['<s>'])
    prompt: Prompt = field(default_factory=lambda: ['USER: {{QUERY}} ASSISTANT:'])
    chat_sep: Optional[Prompt] = field(default_factory=lambda: ['</s>'])
    suffix: Prompt = field(default_factory=lambda: ['</s>'])
    system_prefix: Optional[Prompt] = field(default_factory=lambda: ['<s>{{SYSTEM}} '])
    default_system: Optional[str] = (
        'You are WalkGPT, an accessibility analyst. '
        'For every question, respond with one [assessment]...[/assessment] summary, '
        'then list Accessible features and Non-accessible features with [p]...[/p] labels, '
        'and finish with one [distance]...[/distance] block.'
    )


class WalkGPTTemplate(Template):
    skip_prompt = False
    use_model = True

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        assert media_type == 'image'
        return [[-200], '\n']

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = super()._encode(inputs)
        images = inputs.images or []
        image_sizes = [x.size for x in images]
        if images:
            try:
                from model.llava_walkgpt.mm_utils import process_images
            except Exception:
                from llava.mm_utils import process_images

            model = self.model.model
            if not hasattr(model, 'vision_tower'):
                model = model.model
            image_processor = model.vision_tower.image_processor
            images_tensor = process_images(images, image_processor, model.config)
            encoded['images'] = images_tensor.to(model.dtype).squeeze(0)
            encoded['image_sizes'] = image_sizes
        return encoded

    def _data_collator(self, batch: List[Dict[str, Any]], *, padding_to: Optional[int] = None) -> Dict[str, Any]:
        res = super()._data_collator(batch, padding_to=padding_to)
        images = [b['images'] for b in batch if 'images' in b]
        if images:
            res['images'] = images
            res['image_sizes'] = sum([b['image_sizes'] for b in batch if 'image_sizes' in b], start=[])
        return res


register_template(WalkGPTTemplateMeta(MLLMTemplateType.walkgpt_v1, template_cls=WalkGPTTemplate))