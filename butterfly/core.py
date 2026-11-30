"""Strict data contracts and maximum-cardinality object metrics; no ML dependencies."""
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))
    os.replace(tmp, path)


def load_rows(path):
    path = Path(path)
    if path.suffix.lower() in ('.csv', '.tsv'):
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = f.readline()
            f.seek(0)
            # Sniffing a truncated body fails on long/multiline quoted JSON cells.
            candidates = [sep for sep in (',',';','\t') if 'photo_id' in next(csv.reader([header], delimiter=sep))]
            if len(candidates) != 1:
                raise ValueError('Cannot determine delimiter from the photo_id header')
            rows = list(csv.DictReader(f, delimiter=candidates[0]))
            if any(None in r or any(v is None for v in r.values()) for r in rows):
                raise ValueError('Malformed CSV: row length does not match header')
            return rows
    if path.suffix.lower() == '.json':
        value = json.loads(path.read_text())
        if not isinstance(value, list):
            raise ValueError('JSON input must be an array of records')
        return value
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def photo_id(value):
    if isinstance(value, bool) or not re.fullmatch(r'\d+', str(value)):
        raise ValueError(f'Invalid photo_id: {value!r}')
    return int(value)


def validate_boxes(boxes):
    if not isinstance(boxes, list):
        raise ValueError('boxes must be an explicit list (including [] for a verified negative)')
    result = []
    for b in boxes:
        if not isinstance(b, dict) or not all(k in b for k in ('left', 'top', 'width', 'height')):
            raise ValueError(f'Invalid box schema: {b!r}')
        vals = [b[k] for k in ('left', 'top', 'width', 'height')]
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in vals):
            raise ValueError('Coordinates must be finite numbers')
        x, y, w, h = vals
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 + 1e-7 or y + h > 1 + 1e-7:
            raise ValueError(f'Box outside normalized image or degenerate: {b}')
        result.append(dict(zip(('left', 'top', 'width', 'height'), map(float, vals))))
    return result


def prepare_rows(path, kind, expected=None):
    rows = load_rows(path)
    result, seen = [], set()
    for r in rows:
        pid = photo_id(r['photo_id'])
        if pid in seen:
            raise ValueError(f'Duplicate photo_id {pid}')
        seen.add(pid)
        item = {'photo_id': pid}
        url = r.get('photo_url') or r.get('url')
        local = r.get('image_path')
        if not url and not local:
            raise ValueError(f'{pid}: photo_url or image_path required')
        if url:
            if not url.startswith(('https://', 'http://')):
                raise ValueError(f'{pid}: invalid image URL')
            item['photo_url'] = url
        if local:
            p = Path(local).expanduser()
            item['image_path'] = str((Path(path).resolve().parent / p).resolve())
        if kind == 'gold':
            if r.get('error') not in (None, '', 'null') or r.get('source_state') == 'load_error':
                raise ValueError(f'{pid}: unresolved image error is not a negative label')
            if 'approved_for_golden_set' in r and str(r['approved_for_golden_set']).lower() not in ('true', '1', 'да'):
                raise ValueError(f'{pid}: unapproved review export is not a golden set')
            b = r.get('boxes', r.get('boxes_json'))
            if isinstance(b, str):
                b = json.loads(b)
            item['boxes'] = validate_boxes(b)
            for k in ('group', 'category', 'source_group'):
                if r.get(k):
                    item['group'] = str(r[k])
                    break
        # Exam labels, if present in a source file, are deliberately not retained.
        result.append(item)
    if not result or (expected is not None and len(result) != expected):
        raise ValueError(f'Expected {expected or "nonempty"} images; found {len(result)}')
    return result


def xyxy_box(coords, width=1, height=1):
    if len(coords) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in coords):
        raise ValueError('Invalid xyxy coordinates')
    a, b, c, d = coords
    if c <= a or d <= b:
        raise ValueError('Reversed or zero-area prediction')
    a, c = max(0., min(1., a / width)), max(0., min(1., c / width))
    b, d = max(0., min(1., b / height)), max(0., min(1., d / height))
    return validate_boxes([{'left': a, 'top': b, 'width': c-a, 'height': d-b}])[0]


def parse_qwen(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)[:-3].strip()
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {'boxes'} or not isinstance(value['boxes'], list):
        raise ValueError('Expected exactly {"boxes": [[x1,y1,x2,y2], ...]}')
    out = []
    for box in value['boxes']:
        if not isinstance(box, list) or len(box) != 4 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000 for v in box
        ):
            raise ValueError('Qwen coordinates must be finite numbers in [0,1000]')
        out.append({'box': xyxy_box(box, 1000, 1000), 'score': 1.0})
    return out


def iou(a, b):
    ix = max(0, min(a['left']+a['width'], b['left']+b['width']) - max(a['left'], b['left']))
    iy = max(0, min(a['top']+a['height'], b['top']+b['height']) - max(a['top'], b['top']))
    intersection = ix * iy
    return intersection / (a['width']*a['height'] + b['width']*b['height'] - intersection)


def matching(pred, gold, threshold):
    # Augmenting paths maximize the NUMBER of valid pairs (not greedy max-IoU).
    edges = [[j for j, g in enumerate(gold) if iou(p, g) >= threshold] for p in pred]
    owner = {}

    def augment(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owner or augment(owner[j], visited):
                owner[j] = i
                return True
        return False

    for i in range(len(pred)):
        augment(i, set())
    return [(i, j) for j, i in owner.items()]


def postprocess(detections, threshold, nms_iou):
    candidates = [d for d in detections if d['score'] >= threshold]
    candidates.sort(key=lambda x: (-x['score'], tuple(x['box'].values())))
    keep = []
    for d in candidates:
        if nms_iou is None or all(iou(d['box'], b) <= nms_iou for b in keep):
            keep.append(d['box'])
    return keep


def summarize(details):
    result = {'images': len(details), 'technical_errors': sum(d['error'] is not None for d in details)}
    for suffix in ('50', '75'):
        tp, fp, fn = (sum(d[f'{k}_{suffix}'] for d in details) for k in ('tp', 'fp', 'fn'))
        result.update({f'tp_{suffix}': tp, f'fp_{suffix}': fp, f'fn_{suffix}': fn,
                       f'precision_{suffix}': tp/(tp+fp) if tp+fp else 0.,
                       f'recall_{suffix}': tp/(tp+fn) if tp+fn else 0.,
                       f'f1_{suffix}': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.})
    negatives = [d for d in details if d['gold_count'] == 0]
    result.update(negative_images=len(negatives), negative_fp=sum(d['fp_50'] for d in negatives),
                  negative_images_with_fp=sum(d['fp_50'] > 0 for d in negatives),
                  error_images_50=sum(d['fp_50'] + d['fn_50'] > 0 or d['error'] is not None for d in details),
                  object_errors_50=result['fp_50']+result['fn_50'],
                  seconds=sum(d['seconds'] for d in details))
    result['negative_fpr'] = result['negative_images_with_fp']/len(negatives) if negatives else None
    result['mean_seconds'] = result['seconds']/len(details) if details else 0.
    return result


def evaluate(gold, predictions):
    indexed = {}
    for p in predictions:
        pid = photo_id(p['photo_id'])
        if pid in indexed:
            raise ValueError(f'Duplicate prediction {pid}')
        indexed[pid] = p
    if set(indexed) != {g['photo_id'] for g in gold}:
        raise ValueError('Predictions and golden set must have exactly the same IDs')
    details = []
    for g in gold:
        p = indexed[g['photo_id']]
        err = p.get('error')
        if not err and p.get('boxes') is None:
            raise ValueError('Successful prediction cannot have boxes=null')
        # Failed images remain in denominators: all GT objects count as missed.
        boxes = [] if err else validate_boxes(p['boxes'])
        groups = ['empty' if not g['boxes'] else ('single' if len(g['boxes']) == 1 else 'multiple')]
        if any(b['width']*b['height'] < .01 for b in g['boxes']):
            groups.append('contains_small_object_area_lt_1pct')
        if g.get('group'):
            groups.append('source:' + g['group'])
        d = {'photo_id': g['photo_id'], 'gold_count': len(g['boxes']), 'prediction_count': len(boxes),
             'error': err, 'seconds': p.get('seconds', 0.), 'groups': groups}
        for threshold, suffix in ((.5, '50'), (.75, '75')):
            tp = len(matching(boxes, g['boxes'], threshold))
            d.update({f'tp_{suffix}': tp, f'fp_{suffix}': len(boxes)-tp, f'fn_{suffix}': len(g['boxes'])-tp})
        details.append(d)
    groups = {name: summarize([d for d in details if name in d['groups']])
              for name in sorted({n for d in details for n in d['groups']})}
    return summarize(details), groups, details


def validate_submission(rows, expected_ids, expected_count=400):
    if len(expected_ids) != expected_count or len(set(expected_ids)) != expected_count:
        raise ValueError(f'Exam manifest must have exactly {expected_count} unique IDs')
    if len(rows) != expected_count or {photo_id(r['photo_id']) for r in rows} != set(expected_ids):
        raise ValueError('Submission has missing, duplicate or unexpected IDs')
    for r in rows:
        if set(r) - {'photo_id', 'boxes', 'error'} or r.get('error') is not None:
            raise ValueError('Submission contains errors or unexpected fields')
        validate_boxes(r['boxes'])
