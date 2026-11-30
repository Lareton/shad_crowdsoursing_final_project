"""Configure only the two-attempt exam and the five-page pilot."""
import csv
import json
import os
from datetime import datetime, timezone
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'input'
ROOT = DATA.parent / 'run'
ROOT.mkdir(exist_ok=True)

def expiry():
    value = datetime.fromisoformat(os.environ['TASKS_EXPIRES_UTC'].replace('Z', '+00:00'))
    if value.tzinfo is None or value <= datetime.now(timezone.utc):
        raise ValueError('TASKS_EXPIRES_UTC must be a future timestamp with timezone')
    return value.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')

def verify_account():
    requester = api('GET', '/api/v1/requester')
    if os.environ['TASKS_REQUESTER_NAME'] not in requester['public_name'].values():
        raise ValueError('Requester name does not match TASKS_REQUESTER_NAME')
    if state.get('requester_id',requester['id']) != requester['id']:
        raise ValueError('Saved run belongs to another requester')
    if 'requester_id' not in state:
        remember('requester_id',requester['id'])

STATE = ROOT / 'launch-state.json'
state = json.loads(STATE.read_text()) if STATE.exists() else {}

def api(method, path, body=None):
    token = Path(os.environ['TASKS_TOKEN_FILE']).read_text().strip()
    req = urllib.request.Request('https://tasks.yandex.ru'+path, method=method,
        headers={'Authorization':'OAuth '+token,'Content-Type':'application/json'},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req,timeout=30) as f:
            return json.loads(f.read() or 'null')
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'{method} {path} {exc.code}: '+exc.read().decode()[:2200]) from None

def remember(key,value):
    state[key]=value
    tmp=STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(STATE)

def create(key,path,body):
    if key not in state:
        remember(key,api('POST',path,body)['id'])
    return state[key]

def rows(name):
    with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def configure():
    verify_account()
    end = expiry()
    description='Найдите на фотографии всех бабочек и обведите каждую отдельной рамкой. Учитывайте и дневных, и ночных бабочек, в том числе мотыльков. Определять вид не нужно.'
    instructions='<p>'+description+'</p><p>Всё, что вам хочется назвать бабочкой, считайте бабочкой. Обведите видимые крылья, тело, усики и лапки. Рамки могут пересекаться. Если часть бабочки скрыта или обрезана, выделите видимую часть. Гусениц, куколок, других насекомых и тени оставьте без рамок.</p><p>Выберите результат для каждого кадра. Если фото открылось и бабочек нет, выберите «Бабочек нет». Если не открылось, отметьте «Фото не загрузилось».</p><p>Экзамен: 14 фотографий, проходной результат — 12 из 14. На каждом кадре нужны все объекты, без лишних рамок.</p>'
    examples=rows('honeypots')
    # Reserve the illustrated examples for instruction only, never for hidden scoring.
    for i,caption in [(6,'Одна бабочка — одна плотная рамка.'),(4,'Две бабочки рядом — две отдельные рамки, даже если они пересекаются.'),(5,'Рассмотрите обеих бабочек, включая частично видимые части.'),(7,'На фото пчела. Выберите «Бабочек нет».'),(9,'На фото без бабочек также выберите «Бабочек нет».')]:
        instructions+=f'<p><a href="{examples[i]["photo_url"]}" target="_blank">Открыть пример</a> — {caption}</p>'
    (ROOT/'instruction-example-ids.json').write_text(json.dumps([examples[i]['photo_id'] for i in (6,4,5,7,9)]))
    out=lambda k:{'type':'data.output','path':k}
    has={'type':'condition.required','data':out('boxes')}
    boxed={'type':'condition.equals','data':out('status'),'to':'boxed'}
    neg=lambda c:{'type':'condition.not','condition':c}
    both=lambda a,b:{'type':'condition.all','conditions':[a,b]}
    fields=[{'type':'field.image-annotation','image':{'type':'data.input','path':'photo_url'},'data':out('boxes'),'shapes':{'rectangle':True,'point':False,'polygon':False}},
        {'type':'field.radio-group','label':'Результат для этой фотографии','data':out('status'),'options':[{'value':v,'label':l} for v,l in [('boxed','Все бабочки выделены'),('empty','Бабочек нет'),('load_error','Фото не загрузилось')]],'validation':{'type':'condition.required'}}]
    cfg={'view':{'type':'view.list','items':fields,'validation':{'type':'condition.any','conditions':[both(boxed,has),both(neg(boxed),neg(has))],'hint':'При наличии бабочек добавьте рамки и выберите «Все бабочки выделены». Для остальных ответов удалите рамки.'}},'plugins':[{'type':'plugin.toloka','layout':{'kind':'scroll','taskWidth':800}}]}
    lock={'core':'1.7.0',**{k:'1.0.0' for k in ('field.image-annotation','condition.equals','condition.all','condition.any','condition.not')},'view.list':'1.0.5','field.radio-group':'1.1.10','condition.required':'1.1.5','plugin.toloka':'1.1.8'}
    payload={'public_name':'Выделите бабочек на фотографии','public_description':description,'public_instructions':instructions,'assignments_issuing_type':'AUTOMATED','task_spec':{'input_spec':{'photo_url':{'type':'url','required':True},'photo_id':{'type':'string','required':True}},'output_spec':{'boxes':{'type':'array_json','required':False},'status':{'type':'string','required':True,'allowed_values':['boxed','empty','load_error']}},'view_spec':{'type':'tb','config':json.dumps(cfg,ensure_ascii=False),'lock':lock,'settings':{'showFullscreen':True,'showSubmit':True,'showInstructions':True}}}}
    (ROOT/'project.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    project=create('project','/api/v1/projects',payload)
    skill=create('skill','/api/v1/skills',{'name':'Бабочки — пройден экзамен на рамки','hidden':True})
    for name,title,reward,overlap in [('exam','Экзамен — 14 фото, допуск 12 из 14',8,2),('pilot','Пилот — 20 фото',2.4,1)]:
        filt=[{'category':'profile','key':'languages','operator':'IN','value':'RU'}]
        if name=='pilot':filt.append({'category':'skill','key':skill,'operator':'EQ','value':100})
        pool=create(name,'/api/v1/pools',{'project_id':project,'private_name':title,'public_description':title,'reward_per_assignment':reward,'assignment_max_duration_seconds':1800,'may_contain_adult_content':False,'auto_accept_solutions':True,'will_expire':end,'filter':{'and':filt},'defaults':{'default_overlap_for_new_task_suites':overlap}})
        data=rows('exam') if name=='exam' else json.loads((DATA/'pilot.json').read_text())
        size=14 if name=='exam' else 4
        for i in range(0,len(data),size):
            tasks=[{'input_values':{k:r[k] for k in ('photo_url','photo_id')}} for r in data[i:i+size]]
            create(f'{name}_page_{i//size+1}','/api/v1/task-suites',{'pool_id':pool,'overlap':overlap,'tasks':tasks})
        print(name,pool,api('GET',f'/api/new/requester/pools/{pool}/validate'))
if __name__=='__main__':configure()
