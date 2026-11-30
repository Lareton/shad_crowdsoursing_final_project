"""Optional lightweight real-processor smoke check; downloads tokenizers/configs, not weights.

The neural network outputs below are synthetic. This checks adapter API compatibility,
coordinate decoding and serialization, not model quality or GPU inference.
"""
import json
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import AutoProcessor

from butterfly.models import Detector
from butterfly.pipeline import load_config


def main():
    cfg = load_config('configs/a100.json')
    for name, spec in cfg['models'].items():
        processor = AutoProcessor.from_pretrained(spec['repo'],revision=spec['revision'],use_fast=False)
        if name == 'qwen':
            processor.image_processor.size = dict(spec['image_size'])
            processor.image_processor.min_pixels = spec['image_size']['shortest_edge']
            processor.image_processor.max_pixels = spec['image_size']['longest_edge']
            processor.tokenizer.padding_side = 'left'
        json.dumps(processor.to_dict())
        json.dumps(processor.image_processor.to_dict())
        adapter = Detector.__new__(Detector)
        adapter.spec, adapter.device, adapter.processor = spec, 'cpu', processor

        class FakeNetwork:
            def __call__(self, **inputs):
                length = inputs['input_ids'].shape[-1] if name == 'dino' else 2
                count = inputs['pixel_values'].shape[0]
                assert inputs['input_ids'].shape[0] == count * (2 if name == 'owl' else 1)
                logits = torch.full((count,1,length),8.)
                return SimpleNamespace(logits=logits,pred_boxes=torch.tensor([[[.5,.5,.4,.4]]]).repeat(count,1,1))

            def generate(self, **inputs):
                assert len(inputs['image_grid_thw']) == len(inputs['input_ids']) == 2
                suffix = processor.tokenizer.encode('{"boxes": [[100,200,500,600]]}',add_special_tokens=False)
                return torch.cat([inputs['input_ids'],torch.tensor([suffix,suffix])],dim=1)

        adapter.model = FakeNetwork()
        batch = adapter.predict_batch([Image.new('RGB',(640,480),'white'), Image.new('RGB',(325,745),'black')])
        assert len(batch) == 2
        for boxes, _ in batch:
            assert len(boxes)==1, (name,boxes)
            assert boxes[0]['box']['width'] > 0
            if name == 'qwen':
                assert abs(boxes[0]['box']['left']-.1)<1e-6
        print(name, 'real processor + a batch of synthetic network outputs: OK',flush=True)


if __name__ == '__main__':
    main()
