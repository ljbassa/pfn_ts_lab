"""Verify the task stream on CPU without modifying running training."""
import json,sys
from pathlib import Path
import torch
from pfn_ts.synthetic.task_input import TaskInputPlan, calendar, rng, check_sources, independent_index
from pfn_ts.synthetic import checkpoints
r=Path(sys.argv[1])
root=r/'task_input'
state=checkpoints.read(r/'last.pt')
spec=json.loads((root/'switch.json').read_text())
plans=[]
for rank in range(2):
    plan=TaskInputPlan(root,state['config'],rank,lambda x:x,spec)
    old=state['sampler_state']['ranks'][rank]['sampler']
    assert dict(old['task_input'],sampler=plan.identity['sampler'])==plan.identity
    assert old['completed']==state['global_update']
    plan.completed=13000
    plan.load_state_dict(plan.state_dict(),13000)
    plans.append(plan)
for rows in plan.tasks.values():
    for row in rows:
        t,f=calendar(dict(row,L=96),rng(5))
        assert t.shape==(96+row['H'],) and f.shape==(96+row['H'],14)
        assert torch.all(t.diff()>0) and torch.isfinite(f).all()
print('295 task calendars passed')
for seed in range(1000):
    g=rng(12,seed)
    rows=[]
    for slot in range(32):
        c,n=(40,998) if g.random()<.5 else (160,992)
        idx=independent_index(g,slot,c,n)
        assert 0<=idx<n
        rows.append(dict(base=[c,'independent',idx]))
    check_sources(rows)
print('1000 mixed-width independent updates passed')
for update in range(13000,13003):
    batches=[]
    for pair in zip(*(list(p.batches(update)) for p in plans),strict=True):
        assert pair[0][0].target.shape==pair[1][0].target.shape
        assert pair[0][1][0]['task']==pair[1][1][0]['task']
        batches.append([x[1] for x in pair])
    print(update+1,plan.check_quota(update,batches))
values=torch.arange(20,dtype=torch.float32).reshape(10,2)
plan.data.episode=lambda *args:(values,{})
batch,_,_=plan.data.batch(dict(C=2,L=8,H=2,suite='fev',freq='h'),0,0)
assert torch.equal(batch.inputs.z_context,values[:8].expand(4,-1,-1))
assert torch.equal(batch.target,values[8:].expand(4,-1,-1))
print('unaltered synthetic context and targets passed')
