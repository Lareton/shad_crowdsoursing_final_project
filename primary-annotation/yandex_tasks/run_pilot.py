"""Supervise exactly the authorized exam and pilot; stop at the review checkpoint."""
from launch import ROOT, api, rows, state, remember, verify_account
from datetime import datetime, timezone
from pathlib import Path
import itertools
import json
import time

def iou(a,b):
    l,t,r,d=a; x,y,z,w=b
    inter=max(0,min(r,z)-max(l,x))*max(0,min(d,w)-max(t,y))
    area=(r-l)*(d-t)+(z-x)*(w-y)-inter
    return inter/area if area>0 else 0

def correct(out,gold):
    if out.get('status')!=('boxed' if gold else 'empty'):return False
    boxes=out.get('boxes') or []
    if len(boxes)!=len(gold):return False
    pred=[]
    for box in boxes:
        l,t,w,h=[box[k] for k in ('left','top','width','height')]
        pred.append((l,t,l+w,t+h))
    return any(all(iou(a,b)>=0.5 for a,b in zip(order,gold)) for order in itertools.permutations(pred))

def snapshot(path,obj):
    dest=ROOT/path;tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(dest)

def supervise():
    verify_account()
    end = api('GET','/api/v1/pools/'+state['exam'])['will_expire']
    end = datetime.fromisoformat(end.rstrip('Z')).replace(tzinfo=timezone.utc)
    for name in ('exam','pilot'):
        pool = state[name]
        checks = api('GET',f'/api/new/requester/pools/{pool}/validate')
        if any(v['type']=='MUST_PASS_MODERATION' and v['active'] and
               v.get('parameters',{}).get('status')=='BLOCKED' for v in checks):
            api('PUT','/api/new/requester/poolModeration/'+pool,{'status':'READY'})

    keys={r['photo_id']:json.loads(r['boxes_xyxy_norm']) for r in rows('exam')}
    while True:
        stamp=datetime.now(timezone.utc)
        if stamp >= end:return
        report={};scores=[]
        for name in ('exam','pilot'):
            pool=state[name]
            data=api('GET','/api/v1/pools/'+pool)
            pages=api('GET','/api/v1/task-suites?pool_id='+pool)['items']
            size,overlap,price=(1,2,8) if name=='exam' else (5,1,2.4)
            assert len(pages)==size and data['reward_per_assignment']==price and all(p['overlap']==overlap and len(p['tasks'])==(14 if name=='exam' else 4) for p in pages)
            responses=api('GET','/api/v1/assignments?pool_id='+pool)['items']
            snapshot(name+'-responses.json',responses)
            finished=[r for r in responses if r['status'] in ('ACCEPTED','SUBMITTED')]
            report[name]={'pool':data['status'],'started':len(responses),'finished':len(finished)}
            if name=='exam':
                for a in finished:
                    ids=[task['input_values']['photo_id'] for task in a['tasks']]
                    assert len(ids)==len(a['solutions'])==14 and set(ids)==set(keys)
                    score=sum(correct(s['output_values'],keys[i]) for i,s in zip(ids,a['solutions']))
                    scores.append(score)
                    if score>=12 and 'pass_'+a['id'] not in state:
                        api('PUT','/api/v1/user-skills',{'user_id':a['user_id'],'skill_id':state['skill'],'value':100})
                        remember('pass_'+a['id'],True)
                report[name]['scores']=scores
            if not state.get('opened_'+name) and data['status']=='CLOSED' and len(finished)<size*overlap:
                issues=api('GET','/api/new/requester/pools/'+pool+'/validate')
                blockers=[i for i in issues if i['active'] and i['blocker']]
                report[name]['blockers']=blockers
                if not blockers:
                    op=api('POST','/api/v1/pools/'+pool+'/open')
                    if op:
                        for _ in range(10):
                            status=api('GET','/api/v1/operations/'+op['id'])['status']
                            if status=='SUCCESS':break
                            if status=='FAIL':raise RuntimeError('Open operation failed')
                            time.sleep(1)
                    if api('GET','/api/v1/pools/'+pool)['status']=='OPEN':remember('opened_'+name,True)
            elif data['status']=='OPEN' and not state.get('opened_'+name):remember('opened_'+name,True)
        snapshot('pilot-status.json',{'utc':stamp.isoformat(),**report})
        print(json.dumps(report,ensure_ascii=False),flush=True)
        if report['pilot']['finished']==5 or len(scores)==2 and max(scores)<12:return
        time.sleep(45)
if __name__=='__main__':supervise()
