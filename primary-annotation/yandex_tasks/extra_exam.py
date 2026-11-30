"""Open two additional places on the original exam and grade new submissions."""
from run_pilot import api, state, remember, snapshot, rows, correct
import json
import time
from urllib.error import URLError

def assignments(pool):
    return api('GET',f'/api/v1/assignments?pool_id={pool}&status=ACCEPTED&limit=100')['items']

def start():
    from launch import verify_account
    verify_account()
    main=api('GET','/api/v1/pools/'+state['main'])
    n=len(assignments(state['main']))
    print('Main pages accepted:',n,'of 98.',flush=True)
    if n==98:return False
    assert main['status']=='OPEN' and main['reward_per_assignment']==2.4
    pool=api('GET','/api/v1/pools/'+state['exam'])
    assert pool['reward_per_assignment']==8
    pages=api('GET','/api/v1/task-suites?pool_id='+state['exam'])['items']
    assert len(pages)==1 and pages[0]['id']==state['exam_page_1'] and not pages[0].get('infinite_overlap')
    path='/api/v1/task-suites/'+pages[0]['id']
    if pages[0]['overlap']==2:
        assert len(assignments(state['exam']))==2
        api('PATCH',path+'?open_pool=true',{'overlap':4,'infinite_overlap':False})
    assert api('GET',path)['overlap']==4
    for _ in range(12):
        status=api('GET','/api/v1/pools/'+state['exam'])['status']
        if status=='OPEN' or len(assignments(state['exam']))==4:break
        time.sleep(1)
    else:raise RuntimeError('Exam status: '+status)
    print('Exam:',status,'total cap: 4',flush=True)
    return True

def grade():
    key={r['photo_id']:json.loads(r['boxes_xyxy_norm']) for r in rows('exam')}
    answers=assignments(state['exam'])
    scores=[]
    for a in answers:
        ids=[t['input_values']['photo_id'] for t in a['tasks']]
        assert len(ids)==len(a['solutions'])==14 and set(ids)==set(key)
        score=sum(correct(v['output_values'],key[i]) for i,v in zip(ids,a['solutions']))
        if score>=12 and not state.get('pass_'+a['id']):
            api('PUT','/api/v1/user-skills',{'user_id':a['user_id'],'skill_id':state['skill'],'value':100})
            remember('pass_'+a['id'],True)
        scores.append(score)
    snapshot('exam-expanded-results.json',{'scores':scores,'cap':4})
    snapshot('exam-expanded-responses.json',answers)
    return len(answers)==4

if __name__=='__main__' and start():
    while True:
        try:
            if grade(): break
            p=api('GET','/api/v1/pools/'+state['exam'])
            if p['status'] in ('ARCHIVED','CLOSED') and p.get('last_close_reason')=='EXPIRED':break
        except (URLError,TimeoutError):pass
        time.sleep(20)
