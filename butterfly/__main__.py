import argparse
import json
from pathlib import Path

from .core import load_rows, save_json, validate_submission
from .pipeline import (analyze, download, estimate, inference, load_config, prepare, submit)


def main():
    parser = argparse.ArgumentParser(description='Local butterfly benchmark and Contest JSONL generation')
    parser.add_argument('--work', default='work', help='Persistent directory, preferably Google Drive in Colab')
    parser.add_argument('--config', default=str(Path(__file__).resolve().parent.parent/'configs'/'experiments.json'))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Validate CSV/TSV/JSONL and create canonical manifest')
    p.add_argument('--input', required=True)
    p.add_argument('--kind', choices=['gold','exam'], required=True)
    p.add_argument('--expected', type=int, default=400)
    p = sub.add_parser('download')
    p.add_argument('--kind', choices=['gold','exam'], required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--allow-errors', action='store_true', help='Continue with errors logged in the gold comparison')
    for name in ('pilot','run'):
        p = sub.add_parser(name)
        p.add_argument('--device', choices=['cuda','cpu','mps','auto'], default='cuda')
        p.add_argument('--models', nargs='+', default=['dino','owl','qwen'])
        p.add_argument('--retries', type=int, default=2)
        if name == 'pilot':
            p.add_argument('--limit', type=int, default=12)
        else:
            p.add_argument('--defer-analysis', action='store_true', help='Skip report until all models are run')
    sub.add_parser('analyze')
    sub.add_parser('estimate')
    p = sub.add_parser('submit', help='Generate and validate a local file; never uploads it')
    p.add_argument('--device', choices=['cuda','cpu','mps','auto'], default='cuda')
    p.add_argument('--retries', type=int, default=2)
    p = sub.add_parser('validate-submission')
    p.add_argument('--input', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    work = Path(args.work)
    if args.command == 'prepare':
        result = prepare(args.input, work, args.kind, args.expected)
    elif args.command == 'download':
        result = download(work, args.kind, args.workers, allow_errors=args.allow_errors and args.kind == 'gold')
    elif args.command in ('run','pilot'):
        if args.retries < 1 or (args.command == 'pilot' and args.limit < 1):
            parser.error('retries and pilot limit must be positive')
        # Save hypotheses before even the first model is evaluated.
        plan = work / 'experiment_plan.json'
        if plan.exists() and json.loads(plan.read_text()) != cfg:
            raise ValueError('Experiment plan changed; use a new work directory')
        save_json(plan, cfg)
        for model in args.models:
            if model not in cfg['models']:
                parser.error(f'Unknown model: {model}')
            inference(work, 'gold', model, cfg, args.device,
                      args.limit if args.command == 'pilot' else None, args.retries)
        if args.command == 'pilot':
            result = estimate(work, cfg)
        elif args.defer_analysis:
            result = {'models_processed': args.models}
        else:
            result = analyze(work, cfg)
    elif args.command == 'analyze':
        result = analyze(work, cfg)
    elif args.command == 'estimate':
        result = estimate(work, cfg)
    elif args.command == 'submit':
        result = submit(work, args.device, args.retries)
    else:
        exam = load_rows(work / 'exam.jsonl')
        validate_submission(load_rows(args.input), [r['photo_id'] for r in exam])
        if Path(args.input).stat().st_size > 5*1024*1024:
            raise ValueError('File exceeds 5 MiB')
        result = {'valid': True, 'images': len(exam)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
