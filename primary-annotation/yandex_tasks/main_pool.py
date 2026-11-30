"""Publish the post-pilot instructions, verify the exact inventory, then open this pool once."""
import base64
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone

from launch import api, create, remember, rows, ROOT, DATA, state, verify_account

def example():
    return base64.b64encode((DATA/'tight-box-example.jpg').read_bytes()).decode()

def make_pages():
    pilot={r['photo_id'] for r in json.loads((DATA/'pilot.json').read_text())}
    main=[r for r in rows('production') if r['photo_id'] not in pilot]
    shown=set(json.loads((ROOT/'instruction-example-ids.json').read_text()))
    controls=[r for r in rows('honeypots') if r['photo_id'] not in shown]
    rng=random.Random(11955)
    rng.shuffle(main)
    assert len({r['photo_id'] for r in main})==len(main)==380
    assert len(controls)==9
    sizes=[4]*95+[3]*3
    control_pages=set(rng.sample(range(len(sizes)),len(controls)))
    pages=[]; pos=0
    for i,size in enumerate(sizes):
        count=size-int(i in control_pages)
        page=main[pos:pos+count];pos+=count
        if i in control_pages:page.append(controls.pop())
        rng.shuffle(page)
        pages.append([{'input_values':{k:r[k] for k in ('photo_id','photo_url')}} for r in page])
    assert pos==380 and not controls
    return pages

def inventory(pool):
    r=api('GET','/api/v1/task-suites?limit=100&pool_id='+pool)
    assert not r['has_more']
    return r['items']

def launch():
    verify_account()
    project=state['project']
    payload=json.loads((ROOT/'project.json').read_text())
    url='https://inaturalist-open-data.s3.amazonaws.com/photos/764266647/original.jpg'
    section='<h3>Как провести плотную рамку</h3><p>На фото ниже левый усик выступает далеко за край крыла. Проведите левую сторону рамки у кончика усика, верхнюю и правую — у крайних точек крыла, нижнюю — у нижней лапки. Фон между усиком и крылом останется внутри. Если сторону можно подвинуть внутрь, не обрезав бабочку, подвиньте её.</p>'
    section+=f'<img src="{url}" width="360" alt="Бабочка с длинным усиком" /><p>В задании раскройте «Пример плотной рамки», чтобы увидеть обе рамки на этом фото.</p>'
    cfg=json.loads(payload['task_spec']['view_spec']['config'])
    cfg['view']['items'].insert(0,{'type':'view.collapse','label':'Пример плотной рамки','content':{'type':'view.list','items':[{'type':'view.text','content':'Слева зелёная рамка проходит у кончиков усика, крыла и лапки. Справа красная захватывает лишний фон.'},{'type':'view.image','url':'data:image/jpeg;base64,'+example(),'ratio':[728,240]}]}})
    payload['task_spec']['view_spec']['config']=json.dumps(cfg,ensure_ascii=False)
    payload['task_spec']['view_spec']['lock'].update({'view.collapse':'1.0.0','view.image':'1.0.0','view.text':'1.0.2'})
    payload['public_instructions']=payload['public_instructions'].replace('<p>Экзамен:',section+'<p>Экзамен:',1)
    if not state.get('main_instructions'):
        api('PUT','/api/v1/projects/'+project,payload)
        actual=api('GET','/api/v1/projects/'+project)['public_instructions']
        assert url in actual and "Пример плотной рамки" in actual
        assert "data:image/jpeg;base64," in api('GET','/api/v1/projects/'+project)['task_spec']['view_spec']['config']
        remember('main_instructions',True)
    (ROOT/'main-instructions.html').write_text(payload['public_instructions'])
    pilot=api('GET','/api/v1/pools/'+state['pilot'])
    pages=make_pages()
    pool=create('main','/api/v1/pools',{'project_id':project,'private_name':'Основная разметка — 380 фото','public_description':'Обведите бабочек. До четырёх фотографий на странице.','reward_per_assignment':2.4,'assignment_max_duration_seconds':1800,'may_contain_adult_content':False,'auto_accept_solutions':True,'will_expire':pilot['will_expire'],'filter':pilot['filter'],'defaults':{'default_overlap_for_new_task_suites':1}})
    signature=lambda tasks:tuple(sorted(t['input_values']['photo_id'] for t in tasks))
    existing={signature(p['tasks']) for p in inventory(pool)}
    missing=[{'pool_id':pool,'overlap':1,'tasks':p} for p in pages if signature(p) not in existing]
    if missing:
        api('POST','/api/v1/task-suites?async_mode=false',missing)
    remote=inventory(pool)
    assert Counter(signature(p['tasks']) for p in remote)==Counter(signature(p) for p in pages)
    assert all(p['overlap']==1 and not p.get('infinite_overlap') for p in remote)
    assert api('GET','/api/v1/pools/'+pool)['reward_per_assignment']==2.4
    print('Verified',pool,len(pages),'pages; maximum including commission',round(2.4*1.4*len(pages),2),flush=True)
    while True:
        p=api('GET','/api/v1/pools/'+pool)
        if p['status']=='OPEN':
            remember('main_opened',True);print('OPEN',pool,flush=True);return
        if state.get('main_opened'):return
        blockers=[v for v in api('GET','/api/new/requester/pools/'+pool+'/validate') if v['active'] and v['blocker']]
        if not blockers:
            op=api('POST','/api/v1/pools/'+pool+'/open')
            if op:
                for _ in range(30):
                    op=api('GET','/api/v1/operations/'+op['id'])
                    if op['status']=='SUCCESS':break
                    if op['status']=='FAIL':raise RuntimeError(str(op))
                    time.sleep(1)
                assert op['status']=='SUCCESS'
            continue
        if [b['type'] for b in blockers]!=['MUST_PASS_MODERATION']:raise RuntimeError(str(blockers))
        mod=blockers[0]['parameters']['status']
        if mod=='BLOCKED' and not state.get('main_sent'):
            print(api('PUT','/api/new/requester/poolModeration/'+pool,{'status':'READY'}),flush=True)
            remember('main_sent',True)
        elif mod not in ('READY','PENDING','IN_PROGRESS','ON_MODERATION','IN_REVIEW','CHECKING'):raise RuntimeError(str(blockers))
        print('Moderation',mod,flush=True);time.sleep(20)
if __name__=='__main__':launch()
