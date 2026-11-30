"""Exercise disk checkpoints, resume, model isolation and error handling with a fake detector."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from butterfly.core import save_jsonl
from butterfly.pipeline import download, inference, load_config, predictions


class ProcessorStub:
    image_processor = None

    def __init__(self):
        self.image_processor = self

    def to_dict(self):
        return {'test': True}


class FakeDetector:
    calls = 0
    fail = False

    def __init__(self, spec, device):
        self.processor = ProcessorStub()

    def predict(self, image):
        type(self).calls += 1
        assert isinstance(image, Image.Image)  # No labels, categories or IDs provided.
        if type(self).fail:
            raise ValueError('simulated decoding failure')
        return [], '{"boxes": []}'

    def close(self):
        pass


class Inference(unittest.TestCase):
    def test_checkpoint_resume_and_retry(self):
        cfg = load_config(Path(__file__).parent.parent/'configs/experiments.json')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            image = work/'source.png'
            Image.new('RGB',(40,30),'blue').save(image)
            save_jsonl(work/'gold.jsonl',[{'photo_id':1,'boxes':[],'image_path':str(image)}])
            download(work,'gold')
            FakeDetector.calls, FakeDetector.fail = 0, True
            with patch('butterfly.models.Detector',FakeDetector):
                inference(work,'gold','dino',cfg,'cpu',retries=1)
                failed = predictions(work,'gold',cfg['experiments'][0],cfg)
                self.assertIsNone(failed[0]['boxes'])
                self.assertIn('simulated',failed[0]['error'])
                FakeDetector.fail = False
                inference(work,'gold','dino',cfg,'cpu',retries=1)
                calls = FakeDetector.calls
                inference(work,'gold','dino',cfg,'cpu',retries=1)
                self.assertEqual(FakeDetector.calls,calls)
            p = predictions(work,'gold',cfg['experiments'][0],cfg)
            self.assertEqual(p[0]['boxes'],[])
            self.assertIsNone(p[0]['error'])
            logs = (work/'raw/gold/dino/attempts.jsonl').read_text().splitlines()
            self.assertEqual(len(logs),2)
            self.assertIsNotNone(json.loads(logs[0])['error'])


if __name__ == '__main__':
    unittest.main()
