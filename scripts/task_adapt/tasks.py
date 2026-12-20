"""Extract only protocol fields, target schema widths and timestamp cadences."""
from pathlib import Path
import json,sys
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from collections import Counter
data, source, out = map(Path,sys.argv[1:])
tasks={}
for suite,n in [('time',98),('gift',97),('fev',100)]:
    folder=source/suite/'b11000'
    rows=tasks[suite]=[]
    for item in json.loads((folder/'progress.json').read_text())['tasks']:
        p=json.loads((folder/item['protocol']).read_text())
        for r in p['results']:
            name=item['key']
            if suite=='fev':
                name=r['task_name']
                C=len(r['target']) if isinstance(r['target'],list) else 1
                H=r['horizon']
                file=next((data/'fev_mirror'/r['dataset_config']).glob('*.parquet'))
                col=r['timestamp_column']
                batch=next(pq.ParquetFile(file).iter_batches(batch_size=4,columns=[col]))
                ts=max(batch[col],key=len).values.to_pandas()
                freq=pd.infer_freq(ts[:128])
                if not freq:
                    raise ValueError((name,ts[:12]))
            else:
                H=r['prediction_length']
                freq=r['frequency']
                C=1
                if suite=='time':
                    schema=pa.ipc.open_stream(str(next((data/'time'/r['dataset']).glob('*.arrow')))).schema
                    C=getattr(schema.field('target').type,'list_size',1)
            rows.append(dict(suite=suite,name=name,C=C,H=H,freq=freq,seasonality=r['seasonality']))
    assert len(rows)==len(set(r['name'] for r in rows))==n
    print(suite,len(rows),max(r['C'] for r in rows),Counter(r['freq'] for r in rows))
(out/'tasks.json').write_text(json.dumps(tasks,indent=2))
