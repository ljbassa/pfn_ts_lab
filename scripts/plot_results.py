#!/usr/bin/env python
"""One figure per quantity; standard matplotlib colors. Run after evaluation."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--comparison',default=None)
    a=p.parse_args();run=Path(a.run);out=run/'figures';out.mkdir(exist_ok=True)
    history=pd.read_csv(run/'history.csv')
    fig,ax=plt.subplots();ax.plot(history.epoch,history.train_mse,label='train');ax.plot(history.epoch,history.val_mse,label='validation')
    ax.set(xlabel='Epoch (0-based)',ylabel='Train-standardized MSE');ax.legend();fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=160);plt.close(fig)
    if a.comparison:
        fig,ax=plt.subplots()
        for path in sorted(Path(a.comparison).glob('*/per_horizon.csv')):
            df=pd.read_csv(path);ax.plot(df.horizon_step,df.mse,label=path.parent.name)
        ax.set(xlabel='Forecast horizon step',ylabel='Train-standardized MSE');ax.legend();fig.tight_layout();fig.savefig(out/'horizon_error.png',dpi=160);plt.close(fig)
    print(out)
if __name__=='__main__': main()
