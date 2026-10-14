#!/usr/bin/env python
"""Download official ETTh1, pin the Git revision and checksum; never use another dataset as fallback."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import pandas as pd


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='assets/data/ETTh1.csv')
    p.add_argument('--revision',default=None);a=p.parse_args()
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    lock=out.with_suffix('.source.json')
    if out.exists():
        sha=hashlib.sha256(out.read_bytes()).hexdigest()
        if not lock.exists(): raise SystemExit('Existing CSV has no provenance file; use a new --out path or inspect it manually.')
        meta=json.loads(lock.read_text())
        if meta['sha256']!=sha: raise SystemExit('Existing ETTh1 checksum differs from its source manifest')
        print(f'Already present and verified: {out}');return
    repo='https://github.com/zhouhaoyi/ETDataset.git'
    rev=a.revision or subprocess.check_output(['git','ls-remote',repo,'refs/heads/main'],text=True).split()[0]
    if len(rev)<7: raise SystemExit('Could not resolve ETDataset revision')
    url=f'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{rev}/ETT-small/ETTh1.csv'
    temp=out.with_suffix('.csv.part')
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'pfn-ts-lab/0.1'})
        with urllib.request.urlopen(req,timeout=120) as response,temp.open('wb') as f:
            while chunk:=response.read(1024*1024): f.write(chunk)
        data=pd.read_csv(temp)
        expected=['date','HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
        if list(data.columns)!=expected or len(data)<14400:
            raise RuntimeError('Downloaded file does not match the ETTh1 schema')
        pd.to_datetime(data['date'],errors='raise')
        sha=hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(out)
        lock.write_text(json.dumps({'repository':repo,'revision':rev,'url':url,'sha256':sha,'rows':len(data)},indent=2))
    finally:
        if temp.exists(): temp.unlink()
    print(f'Saved {out}, {len(data)} rows. First 14,400 are used by the configured benchmark split.')

if __name__=='__main__': main()
