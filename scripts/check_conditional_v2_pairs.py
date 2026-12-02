#!/usr/bin/env python3
"""Controlled numerical pairs. These do not establish GP identifiability."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
from dataclasses import replace
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from pfn_ts.synthetic.conditional_v2 import (Mechanism,SystemMechanism,advance_system,
    fit_normal_dynamics,clock_duration,RESPONSE_FAMILIES,threshold_landmark_witness)
from pfn_ts.engine.repro import atomic_json


def main():
    z=np.zeros((300,3));z[[20,80,170],0]=10.
    base=SystemMechanism('controlled',Mechanism(4.,8,.6,.2),'observed_hold',0,1,(2,),
        1,0.,1.,(0.,1.7,1.),2.,.25,(0.,)*3,(1.,)*3,(0,0),'train')
    variants=[base,replace(base,mechanism=Mechanism(4.,23,.6,.2)),
              replace(base,mechanism=Mechanism(12.,8,.6,.2))]
    pairs=[];curves=[]
    for s in variants:
        r=advance_system(z,s);curves.append(r['observed'])
        # Only observed histories; the inverse fits its own offset/loading.
        fit=fit_normal_dynamics(r['observed'][:174,0],r['observed'][:174,1],
            range(2,31),[2.,3.,4.,6.,8.,12.,16.])
        assert fit['best']['tau']==s.mechanism.tau and fit['best']['delay']==s.mechanism.delay
        pairs.append(dict(tau=s.mechanism.tau,delay=s.mechanism.delay,
                          inverse=fit,events=r['state']['events']))
    negative=np.zeros_like(z);negative[170,0]=10.
    families=[advance_system(negative,replace(base,family=f))['observed'] for f in RESPONSE_FAMILIES]
    assert all(np.array_equal(families[0][:174],x[:174]) for x in families[1:])
    assert any(not np.array_equal(families[0][174:],x[174:]) for x in families[1:])
    missing_history=fit_normal_dynamics(families[0][:174,0],families[0][:174,1],
        range(1,31),[2.,3.,4.,6.,8.,12.,16.])
    assert missing_history['runner_up_mse']==missing_history['best']['mse']==0.
    changed=z.copy();changed[175,0]=100.
    r1=advance_system(z,base);r2=advance_system(changed,base)
    assert np.array_equal(r1['gate'],r2['gate'])
    assert not np.array_equal(r1['source'].r[175:],r2['source'].r[175:])
    witness=threshold_landmark_witness(base.mechanism.beta,[.9,1.4],[7,8],.55,1.2)
    atomic_json(ROOT/'artifacts/conditional_v2_pairs.json',dict(status='passed',pairs=pairs,
        same_load_different_tau_durations=[clock_duration(2.,s.mechanism) for s in variants],
        observed_landmark_witness=witness,post_onset_input_invariance=True,
        ambiguous_family_negative=dict(identical_context=True,different_future=True),
        history_removal=dict(first_cue_without_previous_responses=missing_history,
                             unique_dynamics_identified=False),
        scope='Known-role noiseless constant-background probe only. No oracle parameters supplied to inverse; raw landmark detection not solved.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    axes[0].plot(z[:,0],label='same observed driver')
    for s,y in zip(variants,curves):
        label=f'tau={s.mechanism.tau:g}, delay={s.mechanism.delay}'
        axes[1].plot(y[:,1],label=label);axes[2].plot(y[:,2],label=label)
    for ax,title in zip(axes,['Driver','Unaffected normal sentinel','Affected observed-hold response']):
        ax.axvline(174,color='black',linestyle='--');ax.set_ylabel(title);ax.legend(loc='upper left',fontsize=8)
    axes[-1].set_xlabel('Absolute sampling tick; dotted line is forecast cut')
    fig.tight_layout();fig.savefig(ROOT/'artifacts/conditional_v2_pairs.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
