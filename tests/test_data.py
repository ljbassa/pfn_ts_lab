from copy import deepcopy
import inspect
import pandas as pd
import torch
import pytest
from pfn_ts.data.episodes import SeriesTable,EpisodeDataset,collate_episodes,ForecastInputs
from pfn_ts.engine.audit import split_audit
from pfn_ts.model import TemporalPFN


def test_splits_no_target_overlap(cfg):
    table=SeriesTable.read(cfg['data']);info=split_audit(table)
    assert set(info['target_intersections'].values())=={0}
    ds=EpisodeDataset(table,'train')
    assert len(ds)==96-8-6+1
    assert ds.origins[-1]+ds.H==96
    val=EpisodeDataset(table,'val')
    assert val.origins[0]==96
    assert torch.equal(val[0].inputs.z_context,table.values[88:96])


def test_future_poisoning_does_not_change_train(cfg):
    before=SeriesTable.read(cfg['data'])
    f=pd.read_csv(cfg['data']['csv_path']);f.loc[96:,cfg['data']['columns']]+=100000
    f.to_csv(cfg['data']['csv_path'],index=False)
    after=SeriesTable.read(cfg['data'])
    torch.testing.assert_close(before.train_mean,after.train_mean)
    torch.testing.assert_close(before.train_std,after.train_std)
    for idx in [0,20,len(EpisodeDataset(before,'train'))-1]:
        a=EpisodeDataset(before,'train')[idx];b=EpisodeDataset(after,'train')[idx]
        torch.testing.assert_close(a.inputs.z_context,b.inputs.z_context)
        torch.testing.assert_close(a.target,b.target)


def test_first_val_forecast_never_reads_val_targets(cfg):
    a=SeriesTable.read(cfg['data']);ea=collate_episodes([EpisodeDataset(a,'val')[0]])
    f=pd.read_csv(cfg['data']['csv_path']);f.loc[96:,cfg['data']['columns']]*=123
    f.to_csv(cfg['data']['csv_path'],index=False)
    b=SeriesTable.read(cfg['data']);eb=collate_episodes([EpisodeDataset(b,'val')[0]])
    model=TemporalPFN(cfg).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(ea.inputs),model(eb.inputs))
    assert not torch.equal(ea.target,eb.target)


def test_model_forward_accepts_no_future_values():
    assert list(inspect.signature(TemporalPFN.forward).parameters)==['self','inputs']
    assert set(ForecastInputs.__annotations__)=={
        'z_context','t_context','t_query','time_features_context','time_features_query'}


def test_no_context_cross_split_option(cfg):
    cfg['data']['allow_context_before_split']=False
    ds=EpisodeDataset(SeriesTable.read(cfg['data']),'val')
    assert ds.origins[0]==cfg['data']['train_end']+cfg['data']['lookback']


def test_reject_nonfinite_and_unsorted(cfg):
    f=pd.read_csv(cfg['data']['csv_path']);f.loc[2,'v0']=float('nan');f.to_csv(cfg['data']['csv_path'],index=False)
    with pytest.raises(ValueError,match='finite'): SeriesTable.read(cfg['data'])
