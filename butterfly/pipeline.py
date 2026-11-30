import csv
import html
import importlib.metadata
import json
import os
import platform
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .core import (digest, evaluate, file_hash, load_rows, postprocess, prepare_rows,
                   save_json, save_jsonl, validate_submission)


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    experiments = {e['name']: e for e in cfg['experiments']}
    if len(experiments) != len(cfg['experiments']):
        raise ValueError('Duplicate experiment names')
    for name, spec in cfg['models'].items():
        if len(spec['revision']) != 40:
            raise ValueError(f'{name}: pin the exact 40-character weights commit')
    for e in experiments.values():
        if e['model'] not in cfg['models'] or e['threshold'] < cfg['models'][e['model']].get('score_floor', 0):
            raise ValueError('Threshold below stored candidate score floor, or unknown model')
        if e['baseline']:
            base = experiments[e['baseline']]
            changed = [k for k in ('model', 'threshold', 'nms_iou') if e[k] != base[k]]
            if changed != [e['factor']]:
                raise ValueError(f'{e["name"]}: ablation must change exactly one declared factor')
    return cfg


def code_fingerprint():
    return digest({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def append_log(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def image_path(work, pid):
    return Path(work) / 'images' / f'{pid}.image'


def prepare(source, work, kind, expected):
    work = Path(work)
    rows = prepare_rows(source, kind, expected)
    path = work / f'{kind}.jsonl'
    if path.exists() and load_rows(path) != rows:
        raise ValueError(f'{path} already contains a different dataset. Use a new work directory.')
    save_jsonl(path, rows)
    summary = {'kind': kind, 'images': len(rows), 'source_sha256': file_hash(source), 'manifest_sha256': digest(rows)}
    if kind == 'gold':
        summary.update(boxes=sum(len(r['boxes']) for r in rows), negative_images=sum(not r['boxes'] for r in rows))
        summary['source_groups_present'] = any(r.get('group') for r in rows)
    save_json(work / f'{kind}_data_summary.json', summary)
    return summary


def download(work, kind, workers=8, allow_errors=False):
    import requests
    from PIL import Image, ImageOps
    work = Path(work)
    rows = load_rows(work / f'{kind}.jsonl')
    (work / 'images').mkdir(parents=True, exist_ok=True)

    def fetch(r):
        pid = r['photo_id']
        path = image_path(work, pid)
        source = {k: r[k] for k in ('image_path', 'photo_url') if k in r}
        meta_path = path.with_suffix('.meta.json')
        errors = []
        for attempt in range(1, 4):
            try:
                if path.exists() and meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    if meta['source'] != source:
                        raise ValueError('The image source changed for an existing photo_id')
                    if file_hash(path) == meta['sha256']:
                        return {'photo_id': pid, 'error': None, 'attempt_errors': errors}
                if r.get('image_path'):
                    data = Path(r['image_path']).read_bytes()
                else:
                    response = requests.get(r['photo_url'], timeout=(15, 90))
                    response.raise_for_status()
                    data = response.content
                tmp = path.with_suffix('.tmp')
                tmp.write_bytes(data)
                with Image.open(tmp) as im:
                    im.load()
                    oriented = ImageOps.exif_transpose(im)
                    w, h = oriented.size
                os.replace(tmp, path)
                save_json(meta_path, {'source': source, 'sha256': file_hash(path), 'width': w, 'height': h})
                return {'photo_id': pid, 'error': None, 'attempt_errors': errors}
            except Exception as exc:
                errors.append({'attempt': attempt, 'error': f'{type(exc).__name__}: {exc}'})
                time.sleep(min(attempt, 2))
        return {'photo_id': pid, 'error': errors[-1]['error'], 'attempt_errors': errors}

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(fetch, row) for row in rows]), 1):
            result = future.result()
            results.append(result)
            if result['attempt_errors']:
                append_log(work / 'download_attempts.jsonl', result)
            if i % 25 == 0 or i == len(rows):
                print(f'download {kind}: {i}/{len(rows)}', flush=True)
    save_json(work / f'{kind}_downloads.json', results)
    failures = sum(r['error'] is not None for r in results)
    if failures and not allow_errors:
        raise RuntimeError(f'{failures} images failed. Re-run download; no images will be dropped.')
    return {'images': len(rows), 'errors': failures}


def open_image(path, preprocessing):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((preprocessing['max_side'], preprocessing['max_side']), Image.Resampling.LANCZOS)
        return im.copy()


def environment(device):
    import torch
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'accelerate', 'Pillow', 'huggingface-hub', 'numpy', 'scipy'):
        packages[name] = importlib.metadata.version(name)
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
            'device': device, 'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'cuda': torch.version.cuda, 'detector_dtype': 'float32',
            'qwen_dtype': 'float32' if device == 'cpu' else 'float16'}


def inference(work, kind, model_name, cfg, requested_device='cuda', limit=None, retries=2):
    from .models import Detector, select_device, synchronize
    import torch
    work = Path(work)
    device = select_device(requested_device)
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    spec = cfg['models'][model_name]
    batch_size = spec.get('cuda_batch_size', 1) if device == 'cuda' else 1
    if device == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = spec.get('tf32', False)
        torch.backends.cudnn.allow_tf32 = spec.get('tf32', False)
    all_rows = load_rows(work / f'{kind}.jsonl')
    # Pilot includes diverse examples, without feeding the GT or groups to a model.
    rows = all_rows
    if limit:
        rows = sorted(all_rows, key=lambda r: digest(r['photo_id']))[:limit]
    run = work / 'raw' / kind / model_name
    run.mkdir(parents=True, exist_ok=True)
    env = environment(device)
    env['batch_size'] = batch_size
    env['tf32'] = device == 'cuda' and spec.get('tf32', False)
    if device == 'cuda' and spec.get('cuda_bfloat16') and torch.cuda.is_bf16_supported():
        env['qwen_dtype'] = 'bfloat16'
    fingerprint = digest({'model': cfg['models'][model_name], 'preprocessing': cfg['preprocessing'],
                          'seed': cfg['seed'], 'code': code_fingerprint(), 'environment': env})
    meta_path = run / 'run.json'
    if meta_path.exists() and json.loads(meta_path.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Run configuration/code/environment changed. Use a new work directory; do not mix results.')
    meta = {'fingerprint': fingerprint, 'model': cfg['models'][model_name], 'preprocessing': cfg['preprocessing'],
            'environment': env, 'seed': cfg['seed'], 'code_sha256': code_fingerprint()}
    save_json(meta_path, {**(json.loads(meta_path.read_text()) if meta_path.exists() else {}), **meta})
    todo = []
    for r in rows:
        p = run / f'{r["photo_id"]}.json'
        cached = json.loads(p.read_text()) if p.exists() else None
        local = image_path(work, r['photo_id'])
        sha = file_hash(local) if local.exists() else None
        if cached and cached['error'] is None and cached['fingerprint'] == fingerprint and cached['image_sha256'] == sha:
            continue
        todo.append((r['photo_id'], local, sha))
    if not todo:
        print(f'{kind}/{model_name}: all {len(rows)} cached', flush=True)
        return
    started = time.perf_counter()
    model = Detector(cfg['models'][model_name], device)
    load_seconds = time.perf_counter() - started
    try:
        # A warmup is logged separately and never used as a timed dataset prediction.
        warmup_seconds = None
        warmup_error = None
        first = next((path for _, path, _ in todo if path.exists()), None)
        if first:
            started = time.perf_counter()
            try:
                model.predict(open_image(first, cfg['preprocessing']))
                synchronize(device)
            except Exception as exc:
                warmup_error = f'{type(exc).__name__}: {exc}'
            warmup_seconds = time.perf_counter() - started
        save_json(meta_path, {**meta, 'load_seconds': load_seconds, 'warmup_seconds': warmup_seconds,
                              'warmup_error': warmup_error, 'processor': model.processor.to_dict(),
                              'image_processor': model.processor.image_processor.to_dict()})
        def execute(chunk, attempt):
            started = time.perf_counter()
            images = []
            positions = []
            outcomes = [None] * len(chunk)
            for i, (_, path, _) in enumerate(chunk):
                try:
                    images.append(open_image(path, cfg['preprocessing']))
                    positions.append(i)
                except Exception as exc:
                    outcomes[i] = exc
            if images:
                try:
                    synchronize(device)
                    preds = model.predict_batch(images) if len(images) > 1 else [model.predict(images[0])]
                    synchronize(device)
                    if len(preds) != len(images):
                        raise RuntimeError('Batch returned a different number of predictions')
                    for i, pred in zip(positions, preds):
                        outcomes[i] = pred
                except Exception as exc:
                    for i in positions:
                        outcomes[i] = exc
                    if device == 'cuda':
                        torch.cuda.empty_cache()
            elapsed = (time.perf_counter() - started) / len(chunk)
            records = []
            for (pid, _, sha), outcome in zip(chunk, outcomes):
                failed = isinstance(outcome, Exception)
                detections, raw_text = (None, getattr(outcome, 'raw_text', None)) if failed else outcome
                record = {'photo_id': pid, 'detections': detections, 'raw_text': raw_text,
                          'error': f'{type(outcome).__name__}: {outcome}' if failed else None,
                          'seconds': elapsed, 'image_sha256': sha, 'fingerprint': fingerprint}
                records.append(record)
                append_log(run / 'attempts.jsonl', {'attempt': attempt, 'batch_size': len(chunk),
                                                     'timestamp': time.time(), **record})
                save_json(run / f'{pid}.json', record)
            return records

        started = time.perf_counter()
        errors = 0
        for offset in range(0, len(todo), batch_size):
            chunk = todo[offset:offset+batch_size]
            records = execute(chunk, 1)
            for item, record in zip(chunk, records):
                for attempt in range(2, retries + 1):
                    if record['error'] is None:
                        break
                    # Batch shape issues and short generation limits are retried on one image.
                    record = execute([item], attempt)[0]
                errors += record['error'] is not None
            done = offset + len(chunk)
            elapsed = time.perf_counter() - started
            if done == len(todo) or offset == 0 or done % (batch_size * 4) == 0:
                eta = elapsed / done * (len(todo)-done) / 60
                print(f'{kind}/{model_name}: {done}/{len(todo)}, errors={errors}, '
                      f'{elapsed/done:.2f}s/image, ETA {eta:.1f} min', flush=True)
    finally:
        model.close()


def predictions(work, kind, experiment, cfg):
    work = Path(work)
    rows = load_rows(work / f'{kind}.jsonl')
    run = work / 'raw' / kind / experiment['model']
    meta = json.loads((run / 'run.json').read_text()) if (run / 'run.json').exists() else None
    result = []
    for r in rows:
        path = run / f'{r["photo_id"]}.json'
        raw = json.loads(path.read_text()) if path.exists() else {'error': 'not_processed', 'seconds': 0.}
        if path.exists():
            if raw['fingerprint'] != meta['fingerprint']:
                raise ValueError('Stale prediction fingerprint')
            if meta['code_sha256'] != code_fingerprint():
                raise ValueError('Inference code changed since predictions were generated')
            if meta['model'] != cfg['models'][experiment['model']] or meta['preprocessing'] != cfg['preprocessing']:
                raise ValueError('Predictions do not match the selected configuration')
        start = time.perf_counter()
        boxes = None if raw['error'] else postprocess(raw['detections'], experiment['threshold'], experiment['nms_iou'])
        result.append({'photo_id': r['photo_id'], 'boxes': boxes, 'error': raw['error'],
                       'seconds': raw['seconds'] + time.perf_counter() - start})
    return result


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(work, cfg):
    work = Path(work)
    gold = load_rows(work / 'gold.jsonl')
    out = work / 'analysis'
    out.mkdir(exist_ok=True)
    results = []
    for e in cfg['experiments']:
        pred = predictions(work, 'gold', e, cfg)
        overall, groups, details = evaluate(gold, pred)
        save_jsonl(out / f'{e["name"]}.predictions.jsonl', pred)
        save_json(out / f'{e["name"]}.metrics.json', {'overall': overall, 'groups': groups, 'configuration': e})
        save_jsonl(out / f'{e["name"]}.per_image.jsonl', details)
        results.append({'experiment': e['name'], 'model': e['model'], **overall})
    results.sort(key=lambda r: (-r['f1_50'], r['mean_seconds'], r['experiment']))
    save_json(out / 'leaderboard.json', results)
    write_csv(out / 'leaderboard.csv', results)
    indexed = {r['experiment']: r for r in results}
    ablations = []
    for e in cfg['experiments']:
        if e['baseline']:
            a, b = indexed[e['name']], indexed[e['baseline']]
            ablations.append({'experiment': e['name'], 'baseline': e['baseline'], 'factor': e['factor'],
                              'hypothesis_before_run': e['hypothesis'],
                              **{f'delta_{k}': a[k]-b[k] for k in ('f1_50', 'precision_50', 'recall_50', 'fp_50', 'fn_50')}})
    save_json(out / 'ablations.json', ablations)
    attempted = all(
        all((work/'raw'/'gold'/name/f'{r["photo_id"]}.json').exists() for r in gold)
        for name in cfg['models']
    )
    complete = attempted and all(r['technical_errors'] == 0 for r in results)
    can_select = complete or (attempted and cfg.get('select_after_all_attempted', False))
    selected_path = work / 'selected.json'
    if can_select:
        best = results[0]
        e = next(e for e in cfg['experiments'] if e['name'] == best['experiment'])
        selected = {'experiment': e, 'model': cfg['models'][e['model']], 'seed': cfg['seed'],
                    'preprocessing': cfg['preprocessing'], 'gold_sha256': digest(gold),
                    'code_sha256': code_fingerprint(), 'metrics': best, 'all_gold_images_attempted': attempted,
                    'inference_environment': json.loads((work/'raw'/'gold'/e['model']/'run.json').read_text())['environment']}
        save_json(selected_path, selected)
    elif selected_path.exists():
        selected_path.unlink()
    make_report(work, gold, results, ablations, attempted, complete)
    return {'complete': complete, 'all_gold_images_attempted': attempted,
            'best': results[0]['experiment'] if can_select else None,
            'report': str(out / 'report.html')}


def make_report(work, gold, results, ablations, attempted, complete):
    status = ('полный запуск' if complete else 'все кадры обработаны, есть технические ошибки'
              if attempted else 'сравнение ещё не завершено')
    from PIL import Image, ImageDraw
    out = work / 'analysis'
    def table(rows, keys):
        header = ''.join(f'<th>{html.escape(k)}</th>' for k in keys)
        body = ''
        for r in rows:
            values = [f'{r[k]:.4f}' if isinstance(r[k], float) else str(r[k]) for k in keys]
            body += '<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in values)+'</tr>'
        return f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'
    parts = ['<!doctype html><meta charset="utf-8"><title>Сравнение моделей</title>',
             '<style>body{font:16px system-ui;margin:40px;max-width:1500px}table{border-collapse:collapse;font-size:13px}'
             'td,th{padding:8px;border:1px solid #ccc;text-align:left}img{max-width:100%}section{margin:36px 0}</style>',
             '<h1>Сравнение детекторов бабочек</h1>',
             f'<p>{len(gold)} фотографий. Статус: {status}.</p>',
             '<p>Это результаты на датасете выбора конфигурации, а не независимая оценка на экзамене. '
             'Технические ошибки сохранены; соответствующие эталонные объекты учитываются как FN. '
             'Время включает чтение изображения, преобразования, инференс и обработку рамок; загрузка весов и warmup записаны отдельно.</p>',
             table(results, ['experiment','f1_50','precision_50','recall_50','f1_75','fp_50','fn_50',
                             'negative_fp','negative_fpr','technical_errors','mean_seconds'])]
    for e in ablations:
        parts += [f'<section><h2>{html.escape(e["experiment"])}</h2><p>Гипотеза до запуска: '
                  f'{html.escape(e["hypothesis_before_run"])}</p>',
                  table([e], ['baseline','factor','delta_f1_50','delta_precision_50','delta_recall_50','delta_fp_50','delta_fn_50']),
                  '<p>Сопоставьте изменение FP и FN с примерами ниже; причина изменения качества требует просмотра фотографий.</p></section>']
    by_id = {r['photo_id']: r for r in gold}
    for result in results:
        name = result['experiment']
        metrics = json.loads((out / f'{name}.metrics.json').read_text())
        group_rows = [{'group': group, **values} for group, values in metrics['groups'].items()]
        parts += [f'<h2>{html.escape(name)}: группы</h2>', table(group_rows, ['group','images','f1_50','f1_75','fp_50','fn_50'])]
        # Up to six errors for each baseline, including technical failures in the text list.
        if not name.endswith('_base'):
            continue
        details = load_rows(out / f'{name}.per_image.jsonl')
        pred = {p['photo_id']: p for p in load_rows(out / f'{name}.predictions.jsonl')}
        worst = sorted(details, key=lambda d: (-(d['fp_50']+d['fn_50']+int(d['error'] is not None)), d['photo_id']))[:6]
        for d in worst:
            if not (d['fp_50'] or d['fn_50'] or d['error']):
                continue
            pid = d['photo_id']
            parts.append(f'<p>Фото {pid}: FP={d["fp_50"]}, FN={d["fn_50"]}; ошибка: {html.escape(str(d["error"]))}.</p>')
            if not image_path(work, pid).exists():
                continue
            image = open_image(image_path(work, pid), {'max_side': 700})
            canvas = Image.new('RGB', (image.width*2, image.height+28), 'white')
            draw = ImageDraw.Draw(canvas)
            for col, boxes in enumerate((by_id[pid]['boxes'], pred[pid]['boxes'] or [])):
                canvas.paste(image, (col*image.width, 28))
                draw.text((col*image.width+6, 6), 'GOLD' if col == 0 else 'PREDICTION', fill='black')
                for b in boxes:
                    x, y = b['left']*image.width, b['top']*image.height
                    draw.rectangle((col*image.width+x, y+28, col*image.width+x+b['width']*image.width,
                                    y+28+b['height']*image.height), outline='#00b050' if col == 0 else '#f02020', width=3)
            (out / 'examples').mkdir(exist_ok=True)
            relative = f'examples/{name}_{pid}.jpg'
            canvas.save(out / relative, quality=90)
            parts.append(f'<img loading="lazy" src="{relative}" alt="gold and prediction {pid}">')
    if not any(r.get('group') for r in gold):
        parts.append('<p>Категории источника не переданы. Группы построены по разметке: без объектов, один, несколько, '
                     'есть объект площадью менее 1%. Для анализа категорий сбора добавьте столбец group к входному CSV.</p>')
    (out / 'report.html').write_text('\n'.join(parts), encoding='utf-8')


def estimate(work, cfg, exam_count=400):
    work = Path(work)
    count = len(load_rows(work / 'gold.jsonl'))
    summaries = []
    remaining = 0.
    exam_times = []
    for name in cfg['models']:
        run = work / 'raw' / 'gold' / name
        measured = [json.loads(p.read_text()) for p in run.glob('*.json') if p.name != 'run.json']
        good = [r['seconds'] for r in measured if r['error'] is None]
        if not good:
            summaries.append({'model': name, 'measured_images': 0, 'status': 'run pilot first'})
            continue
        mean = statistics.mean(good)
        remain = max(0, count-len(good))*mean
        remaining += remain
        exam_times.append(exam_count*mean)
        summaries.append({'model': name, 'measured_images': len(good), 'mean_seconds': mean,
                          'remaining_gold_minutes': remain/60, 'exam_minutes_if_selected': exam_count*mean/60})
    result = {'models': summaries, 'remaining_gold_minutes': remaining/60,
              'exam_minutes_range': [min(exam_times)/60, max(exam_times)/60] if exam_times else None,
              'note': 'Pilot extrapolation, not a guarantee. Excludes downloads/model loads; allow 30-50% reserve. '
                      'Missing models are NOT included in the total.'}
    save_json(work / 'time_estimate.json', result)
    return result


def submit(work, requested_device, retries=2):
    work = Path(work)
    # A failed rerun must never leave an older file looking ready to submit.
    for filename in ('submission.jsonl', 'submission_validation.json'):
        (work / filename).unlink(missing_ok=True)
    selected = json.loads((work / 'selected.json').read_text())
    if selected['code_sha256'] != code_fingerprint():
        raise ValueError('Code changed since model selection; rerun comparison in a new work directory')
    gold = load_rows(work / 'gold.jsonl')
    if digest(gold) != selected['gold_sha256']:
        raise ValueError('Golden set changed since model selection')
    exam = load_rows(work / 'exam.jsonl')
    if len(exam) != 400 or {r['photo_id'] for r in gold} & {r['photo_id'] for r in exam}:
        raise ValueError('Exam must contain 400 photos and be separate from the golden set')
    e = selected['experiment']
    cfg = {'models': {e['model']: selected['model']}, 'preprocessing': selected['preprocessing'], 'seed': selected['seed']}
    inference(work, 'exam', e['model'], cfg, requested_device, retries=retries)
    pred = predictions(work, 'exam', e, cfg)
    rows = [{k: p[k] for k in ('photo_id','boxes','error')} for p in pred]
    save_jsonl(work / 'exam_predictions_with_errors.jsonl', rows)
    validate_submission(rows, [r['photo_id'] for r in exam])
    contents = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows)
    if len(contents.encode()) > 5 * 1024 * 1024:
        raise ValueError('Submission exceeds 5 MiB')
    save_jsonl(work / 'submission.jsonl', rows)
    save_json(work / 'submission_validation.json', {'images': len(rows), 'sha256': file_hash(work/'submission.jsonl'),
                                                   'selected_experiment': e['name'], 'errors': 0})
    return {'submission': str(work / 'submission.jsonl'), 'images': len(rows)}
