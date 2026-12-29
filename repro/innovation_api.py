import json
import statistics
import time
from pathlib import Path
from monitor import read_records

ARMS=('fixed','unfiltered','confidence')

def estimate(status, summary):
    if status.get('state')=='completed':return 0
    if status.get('state')=='failed':return None
    cfg=status.get('config',{});steps=status.get('total_steps',1500);warm=cfg.get('warmup',500)
    costs=[r['timing']['train_seconds']/max(1,steps-warm) for r in summary if r.get('timing',{}).get('train_seconds')]
    speed=statistics.median(costs[-9:]) if costs else .5
    updates=[e['update_seconds'] for r in summary for e in r.get('update_events',[]) if e.get('update_seconds',0)>0]
    update_cost=statistics.median(updates) if updates else 40
    count=len(cfg.get('update_steps',[500,750,1000,1250]))
    image_index=status.get('image_index',1) or 1
    remaining_images=max(0,status.get('image_count',24)-image_index)
    perimage=25+(warm+3*(steps-warm))*speed+2*count*update_cost
    arm=status.get('arm','warmup');step=status.get('step',0)
    order=status.get('arm_order',list(ARMS))
    if arm not in ARMS:
        current=max(0,warm-step)*speed+3*(steps-warm)*speed+2*count*update_cost
    else:
        idx=order.index(arm)
        current=max(0,steps-step)*speed+(2-idx)*(steps-warm)*speed
        pending_events=sum(x>=step for x in cfg.get('update_steps',[500,750,1000,1250]))
        current+=(pending_events if arm!='fixed' else 0)*update_cost+sum(x!='fixed' for x in order[idx+1:])*count*update_cost
    return current+remaining_images*perimage

def queue_status(experiments, now):
    if not experiments:return dict(state='preparing',remaining_seconds=None,finish_at=None,stages=[])
    by_sigma={j.get('config',{}).get('sigma'):j for j in experiments}
    reference=by_sigma.get(50) or by_sigma.get(25) or experiments[-1]
    total=0.;stages=[];blocked=False
    for sigma in (50,25):
        job=by_sigma.get(sigma)
        if job is None:
            fresh=dict(reference,state='queued',arm='warmup',step=0,image_index=1)
            remaining=estimate(fresh,reference.get('summary',[]))+25
            state='queued'
        else:
            state=job.get('state','loading')
            remaining=estimate(job,job.get('summary',[]))
        if remaining is None:blocked=True
        start=now+total if not blocked else None
        if remaining is not None:total+=remaining
        stages.append(dict(sigma=sigma,state=state,remaining_seconds=remaining,start_at=start,
                           finish_at=now+total if not blocked else None))
    completed=all(s['state']=='completed' for s in stages)
    return dict(state='completed' if completed else 'blocked' if blocked else 'running',
                remaining_seconds=None if blocked else total,finish_at=None if blocked else now+total,
                stages=stages,note='后续尚未启动的噪声设置按现有实测速率估计，非精确承诺；北京时间。')

def payload(runs):
    result=[]
    for path in sorted(Path(runs).glob('*/status.json')):
        try:
            s=json.loads(path.read_bytes())
            if s.get('kind')!='innovation' or s.get('config',{}).get('smoke'):continue
            s['id']=path.parent.name
            summary=path.parent/'summary.json';s['summary']=json.loads(summary.read_bytes()) if summary.exists() else []
            folder=(path.parent/s.get('image_dir','__waiting__')).resolve()
            if not folder.is_relative_to(path.parent.resolve()):continue
            s['curves']={arm:read_records(folder/(arm+'-metrics.jsonl')) for arm in ARMS}
            s['update_history']={}
            for arm in ARMS:
                p=folder/(arm+'-events.json')
                s['update_history'][arm]=json.loads(p.read_bytes()) if p.exists() else []
            s['eta_remaining_seconds']=estimate(s,s['summary'])
            s['eta_finish_at']=time.time()+s['eta_remaining_seconds'] if s['eta_remaining_seconds'] is not None else None
            result.append(s)
        except (OSError,ValueError,KeyError):continue
    now=time.time()
    return {'experiments':result,'server_time':now,'queue':queue_status(result,now)}
