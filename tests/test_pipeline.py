import json
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from butterfly.core import (evaluate, matching, parse_qwen, postprocess, prepare_rows,
                            save_json, save_jsonl, validate_boxes, validate_submission, xyxy_box)
from butterfly.pipeline import analyze, code_fingerprint, load_config, prepare, predictions


def box(x1, x2):
    return xyxy_box([x1, 0, x2, 1])


class Contracts(unittest.TestCase):
    def test_maximum_cardinality_not_greedy(self):
        # p0 can match either gold, p1 only g0. Greedy p0->g0 would lose a TP.
        gold = [box(0, .5), box(.25, .75)]
        pred = [box(.125, .625), box(0, .375)]
        self.assertEqual(len(matching(pred, gold, .5)), 2)

    def test_duplicates_negatives_missing_and_micro_metrics(self):
        gold = [{'photo_id':1, 'boxes':[box(0,.5)]}, {'photo_id':2, 'boxes':[]}]
        pred = [{'photo_id':1, 'boxes':[box(0,.5),box(0,.5)], 'error':None},
                {'photo_id':2, 'boxes':[box(0,.5)], 'error':None}]
        m, groups, _ = evaluate(gold, pred)
        self.assertEqual((m['tp_50'],m['fp_50'],m['fn_50']), (1,2,0))
        self.assertEqual(m['f1_50'], .5)
        self.assertEqual(m['negative_fpr'], 1)
        self.assertEqual(groups['empty']['images'], 1)
        with self.assertRaises(ValueError):
            evaluate(gold, pred[:1])
        with self.assertRaises(ValueError):
            evaluate(gold, pred + pred[:1])

    def test_technical_error_not_dropped(self):
        m, _, d = evaluate([{'photo_id':1,'boxes':[box(0,1)]}],
                           [{'photo_id':1,'boxes':None,'error':'OOM'}])
        self.assertEqual((m['fn_50'],m['technical_errors'],m['images']), (1,1,1))
        self.assertEqual(d[0]['error'], 'OOM')

    def test_iou_075_and_empty_dataset(self):
        m, _, _ = evaluate([{'photo_id':1,'boxes':[box(0,1)]}],
                            [{'photo_id':1,'boxes':[box(0,.6)],'error':None}])
        self.assertEqual((m['tp_50'],m['tp_75']), (1,0))
        m, _, _ = evaluate([{'photo_id':1,'boxes':[]}],[{'photo_id':1,'boxes':[],'error':None}])
        self.assertEqual(m['tp_50'],0)
        self.assertEqual(m['f1_50'],0)

    def test_nms_and_threshold(self):
        detections = [{'box':box(0,.5),'score':.8}, {'box':box(0,.5),'score':.6}, {'box':box(.5,1),'score':.2}]
        self.assertEqual(len(postprocess(detections,.1,.5)),2)
        self.assertEqual(len(postprocess(detections,.1,None)),3)
        self.assertEqual(len(postprocess(detections,.7,.5)),1)

    def test_qwen_explicit_empty_and_malformed(self):
        self.assertEqual(parse_qwen('{"boxes":[]}'), [])
        self.assertEqual(parse_qwen('```json\n{"boxes":[[0,0,1000,1000]]}\n```')[0]['box'],box(0,1))
        for text in ['no butterflies', '{}', '{"boxes":null}', '{"boxes":[[100,0,0,5]]}',
                     '{"boxes":[[0,0,1001,1000]]}', '{"boxes":[[true,0,1,1]]}']:
            with self.subTest(text=text), self.assertRaises((ValueError,TypeError)):
                parse_qwen(text)

    def test_submission_contract(self):
        rows = [{'photo_id':i,'boxes':[],'error':None} for i in range(400)]
        validate_submission(rows,list(range(400)))
        for bad in [rows[:-1], rows[:-1]+rows[:1], [{**rows[0],'error':'failed'}]+rows[1:],
                    [{**rows[0],'boxes':None}]+rows[1:]]:
            with self.assertRaises(ValueError):
                validate_submission(bad,list(range(400)))
        with self.assertRaises(ValueError):
            validate_boxes([{'left':0,'top':0,'width':float('nan'),'height':1}])

    def test_prepare_preserves_all_and_rejects_review_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'data.jsonl'
            save_jsonl(p,[{'photo_id':1,'photo_url':'https://example.org/1','boxes':[]}])
            self.assertEqual(prepare_rows(p,'gold',1)[0]['boxes'],[])
            self.assertNotIn('boxes',prepare_rows(p,'exam',1)[0])
            save_jsonl(p,[{'photo_id':1,'photo_url':'https://example.org/1','boxes':[], 'approved_for_golden_set':'Нет'}])
            with self.assertRaises(ValueError):
                prepare_rows(p,'gold',1)

    def test_real_golden_csv_and_multiline_json(self):
        actual = Path(__file__).parent.parent/'data/golden_set.csv'
        if actual.exists():
            rows = prepare_rows(actual,'gold',400)
            self.assertEqual(sum(len(r['boxes']) for r in rows),399)
            self.assertEqual(sum(not r['boxes'] for r in rows),108)
        for delimiter in (',',';','\t'):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)/'data.csv'
                with p.open('w',newline='',encoding='utf-8-sig') as f:
                    writer = csv.DictWriter(f,fieldnames=['photo_id','photo_url','boxes'],delimiter=delimiter)
                    writer.writeheader()
                    writer.writerow({'photo_id':1,'photo_url':'https://example.org/1',
                                     'boxes':json.dumps([box(0,1)],indent=2)})
                self.assertEqual(prepare_rows(p,'gold',1)[0]['boxes'],[box(0,1)])

    def test_full_analysis_and_partial_block(self):
        cfg = load_config(Path(__file__).parent.parent/'configs/experiments.json')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            save_jsonl(work/'gold.jsonl',[{'photo_id':1,'boxes':[box(0,.5)],'photo_url':'https://example.org/1'},
                                          {'photo_id':2,'boxes':[],'photo_url':'https://example.org/2'}])
            for name, spec in cfg['models'].items():
                run = work/'raw'/'gold'/name
                save_json(run/'run.json',{'fingerprint':'x','model':spec,'preprocessing':cfg['preprocessing'],
                                          'code_sha256':code_fingerprint(),'environment':{}})
                for pid in (1,2):
                    save_json(run/f'{pid}.json',{'photo_id':pid,'error':None,'fingerprint':'x','seconds':1,
                        'detections':[{'box':box(0,.5),'score':.9}] if pid==1 else []})
            result = analyze(work,cfg)
            self.assertTrue(result['complete'])
            self.assertTrue((work/'selected.json').exists())
            self.assertTrue((work/'analysis'/'report.html').exists())
            (work/'raw'/'gold'/'qwen'/'2.json').unlink()
            result = analyze(work,cfg)
            self.assertFalse(result['complete'])
            self.assertFalse((work/'selected.json').exists())


if __name__ == '__main__':
    unittest.main()
