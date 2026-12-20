from collections import Counter
from pathlib import Path
import sys,json
base=Path(sys.argv[1])
tasks=json.loads((base/'task_input/tasks.json').read_text())
c=Counter()
suites,contexts,families,names=Counter(),Counter(),Counter(),Counter()
prev=None
for line in (base/'episode_lineage.jsonl').open('rb'):
    if line.startswith(b'{"global_update":12') and int(line.split(b',',1)[0][17:])<=12500:continue
    if b'"visible_active"' not in line: continue
    update=json.loads(line)
    if not int(sys.argv[2])<=update['global_update']<=int(sys.argv[3]):continue
    c['updates']+=1
    systems=set(); sources=set(); blocks=set(); collisions=set(); reused=set()
    for pair in update['microbatches']:
        t=pair[0][0]['task']; L,H,C=t['L'],t['H'],t['C']
        assert {k:v for k,v in t.items() if k!='L'} in tasks[t['suite']]
        name=t['suite'],t['name']
        if name==prev:c['adjacent repeat']+=1
        prev=name
        names[name]+=1
        suites[t['suite']]+=1
        contexts[L]+=1
        for rows in pair:
            assert [r['kind'] for r in rows]==['raw','raw','natural','active']
            for r in rows:
                assert r['task']==t
                assert len(set(r['targets']))==len(r['targets'])==min(C,8) and 0<=min(r['targets'])<=max(r['targets'])<C
                assert len(set(r['visible']))==C
                assert r['start']+L+H<=(2048 if H>336 else 1024)
                if r['kind']!='raw':
                    assert r['start']>=320 and r['system'] not in systems
                    systems.add(r['system'])
                if r['kind']=='active':
                    assert r['visible_active']
                    families[r['family']]+=1
                if r['kind']=='natural':c['natural active' if r['visible_active'] else 'natural quiet']+=1
                k=r['base']
                if k[0]=='long':
                    ids=group={('long',x) for x in k[1]}
                elif k[1]=='independent':
                    group={('ind',20*k[2]+j) for j in range(k[0])}
                    ids={('ind',20*k[2]+j) for j in k[3]}
                else:
                    group=ids={('corr',k[0],k[2])}
                collisions.update(ids & sources);sources.update(ids)
                reused.update(group & blocks);blocks.update(group)
    if collisions:
        c['overlapping source updates']+=1;c['duplicate source rows']+=len(collisions)
    if reused:c['overlapping blocks updates']+=1
print(c,suites,contexts,families)
for s in tasks:print(s,Counter(names[(s,t['name'])] for t in tasks[s]))
