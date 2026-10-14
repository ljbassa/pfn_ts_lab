from pathlib import Path
import csv
import numpy as np
import torch
from .repro import atomic_json


def calculate(pred,truth,train_std):
    # All tensors are raw values. Same train-fitted scale for all variants/origins.
    error=(pred-truth).double()
    scaled=error/train_std.double()[None,None,:]
    return {'mse':float(scaled.square().mean()),'mae':float(scaled.abs().mean()),
            'raw_mse':float(error.square().mean()),'raw_mae':float(error.abs().mean()),
            'n_origins':int(pred.shape[0]),'horizon':int(pred.shape[1]),'n_variables':int(pred.shape[2])}


def write_evaluation(outdir,pred,truth,origins,table,metadata,save_predictions=True):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    result={**calculate(pred,truth,table.train_std),**metadata}
    atomic_json(outdir/'metrics.json',result)
    error=(pred-truth).double()/table.train_std.double()[None,None,:]
    with (outdir/'per_horizon.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['horizon_step','mse','mae'])
        for h in range(pred.shape[1]):
            w.writerow([h+1,float(error[:,h].square().mean()),float(error[:,h].abs().mean())])
    with (outdir/'per_variable.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['variable','mse','mae'])
        for j,c in enumerate(table.columns):
            w.writerow([c,float(error[:,:,j].square().mean()),float(error[:,:,j].abs().mean())])
    with (outdir/'origins.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['origin_first_query_0based','last_observed_time','first_query_time','last_query_time'])
        H=pred.shape[1]
        for o in origins.tolist():
            w.writerow([o,table.timestamps[o-1],table.timestamps[o],table.timestamps[o+H-1]])
    if save_predictions:
        np.savez_compressed(outdir/'predictions.npz',pred=pred.numpy(),target=truth.numpy(),
                            origins=origins.numpy(),columns=np.array(table.columns),
                            train_std=table.train_std.numpy(),train_mean=table.train_mean.numpy())
    return result
