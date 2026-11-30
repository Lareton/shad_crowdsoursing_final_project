"""All adapters accept only an RGB image and a fixed, dataset-independent prompt."""
from .core import parse_qwen, xyxy_box


class ModelOutputError(ValueError):
    def __init__(self, message, raw_text):
        super().__init__(message)
        self.raw_text = raw_text


def select_device(requested):
    import torch
    if requested != 'auto':
        if requested == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: enable a GPU runtime in Colab')
        return requested
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def synchronize(device):
    import torch
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


class Detector:
    def __init__(self, spec, device):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Qwen3VLForConditionalGeneration
        self.spec, self.device = spec, device
        repo, rev = spec['repo'], spec['revision']
        # Processor implementation and weights are both pinned to the same commit.
        self.processor = AutoProcessor.from_pretrained(repo, revision=rev, use_fast=False)
        if spec['family'] == 'qwen':
            self.processor.image_processor.size = dict(spec['image_size'])
            self.processor.image_processor.min_pixels = spec['image_size']['shortest_edge']
            self.processor.image_processor.max_pixels = spec['image_size']['longest_edge']
            self.processor.tokenizer.padding_side = 'left'
            dtype = torch.float32 if device == 'cpu' else torch.float16
            if device == 'cuda' and spec.get('cuda_bfloat16') and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                repo, revision=rev, torch_dtype=dtype, attn_implementation='sdpa').to(device).eval()
        else:
            kwargs = {'disable_custom_kernels': True} if spec['family'] == 'dino' else {}
            # fp32 detector inference is portable and avoids half-precision instability.
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                repo, revision=rev, torch_dtype=torch.float32, **kwargs).to(device).eval()

    def predict(self, image):
        outcome = self.predict_batch([image])[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def predict_batch(self, images):
        """Return one prediction or one decoding error for each input image."""
        import torch
        spec = self.spec
        with torch.inference_mode():
            if spec['family'] == 'qwen':
                return self._generate_boxes(images)
            queries = [spec['prompt']] * len(images)
            inputs = self.processor(images=images, text=queries, return_tensors='pt').to(self.device)
            outputs = self.model(**inputs)
            sizes = [(im.height, im.width) for im in images]
            if spec['family'] == 'dino' and not spec.get('decode_text_labels', True):
                from transformers.image_transforms import center_to_corners_format
                # Same scores and boxes as the processor, without decoding unused phrases.
                confidence = outputs.logits.sigmoid().amax(dim=-1).float().cpu()
                corners = center_to_corners_format(outputs.pred_boxes).float().cpu()
                results = []
                for scores, boxes, im in zip(confidence, corners, images):
                    keep = scores > spec['score_floor']
                    scale = boxes.new_tensor([im.width, im.height, im.width, im.height])
                    results.append({'scores': scores[keep], 'boxes': boxes[keep] * scale})
            elif spec['family'] == 'dino':
                results = self.processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=spec['score_floor'],
                    text_threshold=spec['text_threshold'], target_sizes=sizes)
            else:
                results = self.processor.post_process_grounded_object_detection(
                    outputs, threshold=spec['score_floor'], target_sizes=sizes, text_labels=queries)
            return [self._decode_detections(result, im) for result, im in zip(results, images)]

    def _decode_detections(self, result, image):
        import math
        detections = []
        for box, score in zip(result['boxes'].detach().cpu().tolist(), result['scores'].detach().cpu().tolist()):
            if not math.isfinite(score) or not all(math.isfinite(v) for v in box):
                return ValueError('Model produced non-finite scores or coordinates')
            x1, y1, x2, y2 = box
            # An entirely off-image candidate cannot cover a visible object.
            if min(x2, image.width) <= max(x1, 0) or min(y2, image.height) <= max(y1, 0):
                continue
            detections.append({'box': xyxy_box(box, image.width, image.height), 'score': float(score)})
        return detections, None

    def _generate_boxes(self, images):
        spec = self.spec
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': images[0]}, {'type': 'text', 'text': spec['prompt']}]}]
        template = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[template] * len(images), images=images,
                                padding=True, return_tensors='pt').to(self.device)
        max_tokens = spec.get('batch_max_new_tokens', spec['max_new_tokens']) if len(images) > 1 else spec['max_new_tokens']
        output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                     max_new_tokens=max_tokens, use_cache=True)
        sequences = output[:, inputs['input_ids'].shape[1]:]
        decoded = self.processor.batch_decode(sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results = []
        for raw in decoded:
            try:
                # A syntactically complete object is safe even at the token limit.
                results.append((parse_qwen(raw), raw))
            except (ValueError, TypeError) as exc:
                results.append(ModelOutputError(str(exc), raw))
        return results

    def close(self):
        import gc
        import torch
        del self.model, self.processor
        gc.collect()
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        elif self.device == 'mps':
            torch.mps.empty_cache()
