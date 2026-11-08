from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from pfn_ts.config import load_config


@pytest.fixture(autouse=True)
def small_cpu_threads():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def cfg(tmp_path):
    n=192;t=np.arange(n);rng=np.random.default_rng(31)
    frame=pd.DataFrame({'date':pd.date_range('2000-01-01',periods=n,freq='h')})
    for j in range(3): frame[f'v{j}']=0.1*j+np.sin(t/(3+j))+0.01*rng.normal(size=n)
    path=tmp_path/'fixture.csv';frame.to_csv(path,index=False)
    repo=Path(__file__).parents[1]
    c=load_config(repo/'configs/experiment/debug_cpu.yaml')
    c['data'].update(csv_path=str(path),columns=['v0','v1','v2'],train_end=96,val_end=144,test_end=192,lookback=8,horizon=6)
    # These historical model/gradient fixtures retain the original relative basis.
    c['module'].update(d_model=8,n_heads=2,n_layers=1,features_per_variable=2,
                       periods_hours=[6.,24.],time_feature_mode='relative')
    c['training'].update(epochs=2,steps_per_epoch=2,batch_size=1,log_every=1,patience=4)
    c['evaluation'].update(stride=12,batch_size=1,save_predictions=True)
    c['run'].update(device='cpu',output_dir=str(tmp_path/'run'))
    return c
