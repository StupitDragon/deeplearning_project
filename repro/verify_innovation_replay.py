"""One-time on-server interruption test; writes evidence, never changes thresholds."""
import json
import subprocess
import time
from pathlib import Path

ROOT=Path('/opt/zshpd-repro')
job=ROOT/'runs/innovation-v1-sigma50'
proof=job/'replay-verification.json'
deadline=time.time()+900
def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None
def rows(path):
    result=[]
    try:
        for line in path.read_text().splitlines():
            try:result.append(json.loads(line))
            except ValueError:pass
    except OSError:pass
    return result
if proof.exists():raise SystemExit('Replay evidence already exists; not repeating disruption')
while time.time()<deadline:
    s=read(job/'status.json') or {}
    step=s.get('step',0)
    if s.get('arm')=='confidence' and s.get('image_index')==1 and s.get('state')=='training' and step>=550 and step%100==50 and step not in (750,1250):
        target=step;folder=job/s['image_dir'];metric=folder/'confidence-metrics.jsonl'
        before=next((r for r in reversed(rows(metric)) if r['step']==target),None)
        if before is None:time.sleep(.5);continue
        events_before=read(folder/'confidence-events.json')
        started=time.time()
        subprocess.run(['systemctl','restart','zshpd-innovation'],check=True)
        while time.time()<deadline:
            records=rows(metric)
            after=next((r for r in reversed(records) if r['step']==target and r['elapsed']!=before['elapsed']),None)
            current=read(job/'status.json') or {}
            if after and current.get('updated_at',0)>started:
                fields=['loss','psnr','ssim','match_precision','match_rmse']
                deltas={f:abs(before[f]-after[f]) for f in fields}
                events_after=read(folder/'confidence-events.json')
                same_updates=[e['step'] for e in events_before]==[e['step'] for e in events_after]
                passed=all(d==0 for d in deltas.values()) and same_updates and len({e['step'] for e in events_after})==len(events_after)
                evidence=dict(passed=passed,target_step=target,deltas=deltas,updates_before=[e['step'] for e in events_before],updates_after=[e['step'] for e in events_after],verified_at=time.time())
                proof.write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence),flush=True)
                raise SystemExit(0 if passed else 1)
            time.sleep(1)
        break
    time.sleep(1)
proof.write_text(json.dumps(dict(passed=False,reason='Timed out before replay comparison',time=time.time())))
raise SystemExit(1)
