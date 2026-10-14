#!/usr/bin/env python
"""Engineering smoke ONLY: generated fixture + debug ridge, not an ETTh1 result."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
from pfn_ts.config import load_config
from pfn_ts.engine.trainer import train
from pfn_ts.cli import eval_checkpoint


def main():
    root=Path('runs/offline_demo')
    if (root/'config.json').exists(): raise SystemExit('runs/offline_demo exists; choose/remove the disposable demo folder explicitly')
    root.mkdir(parents=True,exist_ok=True)
    t=np.arange(240);rng=np.random.default_rng(1)
    frame=pd.DataFrame({'date':pd.date_range('2000-01-01',periods=len(t),freq='h')})
    for i in range(3): frame[f'v{i}']=np.sin(t/(4+i))+0.02*rng.normal(size=len(t))
    csv=root/'GENERATED_TEST_FIXTURE.csv';frame.to_csv(csv,index=False)
    c=load_config('configs/experiment/debug_cpu.yaml')
    c['data'].update(csv_path=str(csv),columns=['v0','v1','v2'],train_end=120,val_end=180,test_end=240,lookback=12,horizon=8)
    c['run']['output_dir']=str(root)
    c['evaluation']['stride']=12
    train(c)
    eval_checkpoint(root/'best.pt','val',False)
    print('ENGINEERING DEMO ONLY. Do not put its numbers in a forecasting result table.')
if __name__=='__main__': main()
