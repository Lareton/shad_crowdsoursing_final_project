"""Read the two production pools, split hidden controls, and export accepted answers."""
import json
from launch import api, rows, ROOT, state, verify_account
from run_pilot import correct, snapshot


def accepted(pool):
    url = f'/api/v1/assignments?pool_id={pool}&status=ACCEPTED&limit=100&sort=id'
    cursor = ''
    while True:
        page = api('GET', url + cursor)
        yield from page['items']
        if not page['has_more']:
            break
        cursor = '&id_gt=' + page['items'][-1]['id']


def export():
    verify_account()
    excluded = set(json.loads((ROOT/'instruction-example-ids.json').read_text()))
    controls = {r['photo_id']: json.loads(r['boxes_xyxy_norm']) for r in rows('honeypots')
                if r['photo_id'] not in excluded}
    dataset = {r['photo_id'] for r in rows('production')}
    results, checks = {}, {}
    for name in ('pilot','main'):
        assignments = list(accepted(state[name]))
        snapshot(name+'-accepted.json', assignments)
        for a in assignments:
            if len(a['tasks']) != len(a['solutions']):
                raise ValueError('Missing solutions in '+a['id'])
            for t,s in zip(a['tasks'],a['solutions']):
                pid = t['input_values']['photo_id']
                answer = s['output_values']
                if pid in results or pid in checks:
                    raise ValueError('Duplicate response for '+pid)
                if pid in controls:
                    checks[pid] = correct(answer, controls[pid])
                elif pid in dataset:
                    results[pid] = dict(photo_id=pid,status=answer['status'],boxes=answer.get('boxes') or [],
                                        worker_id=a['user_id'],assignment_id=a['id'])
                else:
                    raise ValueError('Unexpected photo '+pid)
    snapshot('control-results.json',checks)
    destination = ROOT/'for-review.jsonl'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(v)+'\n' for v in results.values()))
    temporary.replace(destination)
    print(f'Фото: {len(results)}/{len(dataset)}. Верных контролей: {sum(checks.values())}/{len(checks)} полученных (ожидается {len(controls)}).')

if __name__ == '__main__':
    export()
