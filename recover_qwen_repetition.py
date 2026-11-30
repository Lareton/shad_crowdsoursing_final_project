"""Recover complete Qwen boxes from an output truncated inside a repetition loop."""

import argparse
import json
import re
from pathlib import Path

from butterfly.core import evaluate, load_rows, parse_qwen, postprocess, save_json, save_jsonl, validate_submission


HEADER = re.compile(r'^\s*(?:```json\s*)?\{\s*"boxes"\s*:\s*\[')
BOX = re.compile(r'\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]\s*')


def complete_boxes_in_repeated_output(text):
    """Require a structured prefix, a truncated tail, and three exact cycles."""
    header = HEADER.match(text)
    if not header:
        raise ValueError('Missing Qwen boxes prefix')
    cursor = header.end()
    boxes = []
    while match := BOX.match(text, cursor):
        boxes.append(tuple(map(int, match.groups())))
        cursor = match.end()
        if text[cursor:cursor+1] != ',':
            break
        cursor += 1
    remainder = text[cursor:].strip()
    if len(remainder) > 25 or not re.fullmatch(r'(?:\[\s*[\d,\s]*)?', remainder):
        raise ValueError('Output does not end in a truncated coordinate list')
    for period in range(1, len(boxes) // 3 + 1):
        if boxes[-3*period:] == boxes[-period:] * 3:
            # Keep only coordinate tuples the model actually emitted in full.
            return list(dict.fromkeys(boxes))
    raise ValueError('No exact repetition cycle in Qwen output')


def recover(kind, predictions, work, experiment):
    rows = []
    events = []
    for row in predictions:
        pid = row['photo_id']
        if row.get('error'):
            try:
                path = work / 'raw' / kind / 'qwen' / f'{pid}.json'
                raw = json.loads(path.read_text())
                if not str(raw.get('error')).startswith('ModelOutputError:'):
                    raise ValueError('Prediction failed outside the Qwen output parser')
                coords = complete_boxes_in_repeated_output(raw.get('raw_text') or '')
                candidates = parse_qwen(json.dumps({'boxes': coords}))
                boxes = postprocess(candidates, experiment['threshold'], experiment['nms_iou'])
                events.append({'kind': kind, 'photo_id': pid, 'original_error': row['error'],
                               'recovered': True, 'complete_unique_boxes': len(coords)})
                row = {**row, 'boxes': boxes, 'error': None}
            except (OSError, ValueError, TypeError) as exc:
                events.append({'kind': kind, 'photo_id': pid, 'original_error': row['error'],
                               'recovered': False, 'reason': str(exc)})
        rows.append(row)
    return rows, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--gold-only', action='store_true')
    args = parser.parse_args()
    work = args.work
    experiment = json.loads((work / 'selected.json').read_text())['experiment']
    if experiment['model'] != 'qwen':
        raise ValueError('Repetition recovery requires a selected Qwen configuration')
    gold = load_rows(work / 'gold.jsonl')
    original = load_rows(work / 'analysis' / f'{experiment["name"]}.predictions.jsonl')
    corrected, events = recover('gold', original, work, experiment)
    before, _, _ = evaluate(gold, original)
    after, groups, _ = evaluate(gold, corrected)
    report = {'experiment': experiment, 'gold_before': before, 'gold_after': after,
              'gold_groups_after': groups, 'events': events}
    save_jsonl(work / 'analysis' / 'qwen_recovered.predictions.jsonl', corrected)
    if args.gold_only:
        save_json(work / 'repetition_recovery.json', report)
        print(json.dumps({'gold_f1_before': before['f1_50'], 'gold_f1_after': after['f1_50'],
                          'gold_errors_after': after['technical_errors']}, indent=2))
        return
    expected_ids = [r['photo_id'] for r in load_rows(work / 'exam.jsonl')]
    original_exam = load_rows(work / 'exam_predictions_with_errors.jsonl')
    exam, exam_events = recover('exam', original_exam, work, experiment)
    report['events'].extend(exam_events)
    save_json(work / 'repetition_recovery.json', report)
    validate_submission(exam, expected_ids)
    output_path = work / 'submission.jsonl'
    save_jsonl(output_path, exam)
    if output_path.stat().st_size > 5 * 1024 * 1024:
        output_path.unlink()
        raise ValueError('Submission exceeds 5 MiB')
    print(f'Validated {len(exam)} images, recovered {sum(e["recovered"] for e in exam_events)} outputs')


if __name__ == '__main__':
    main()
