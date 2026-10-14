#!/usr/bin/env python
"""Download the official 16M checkpoint and locate a compatible official code revision.

Do not guess missing tf_* keys. Do not use strict=False. Do not silently substitute
random weights or another backbone. A candidate is accepted only after a real
strict-load + forward + dL/dX backward probe succeeds on THIS machine.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import torch
from pfn_ts.engine.repro import atomic_json,sha256_file,python_source_digest

REPO='https://github.com/limix-ldm-ai/LimiX.git'
# Official repository commit reviewed when writing this scaffold. Resolve to full SHA locally.
REVIEWED_TIP='516bf39'
MODEL_URL='https://huggingface.co/stable-ai/LimiX-16M/resolve/main/LimiX-16M.ckpt'
# HF blob page publishes this SHA256; refuse a changed checkpoint under the same filename.
MODEL_SHA='ee6d6ae865821ca790a40a0199d09a662f4509da5e4c26535809432e599e7a52'
LICENSE_URL='https://huggingface.co/stable-ai/LimiX-16M/raw/main/LICENSE.txt'


def git(repo,*args,check=True):
    return subprocess.run(['git','-C',str(repo),*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=check)


def get_text(repo,rev,path):
    proc=git(repo,'show',f'{rev}:{path}',check=False)
    return proc.stdout if proc.returncode==0 else ''


def download(url,path):
    tmp=path.with_suffix(path.suffix+'.part')
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'pfn-ts-lab/0.1'})
        with urllib.request.urlopen(req,timeout=180) as r,tmp.open('wb') as f:
            while block:=r.read(1024*1024): f.write(block)
        tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()


def export_revision(repo,rev,destination):
    if destination.exists(): shutil.rmtree(destination)
    destination.mkdir(parents=True)
    archive=subprocess.check_output(['git','-C',str(repo),'archive','--format=tar',rev])
    with tarfile.open(fileobj=io.BytesIO(archive),mode='r:') as tar:
        tar.extractall(destination,filter='data')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--accept-limix-license',action='store_true')
    p.add_argument('--revision',default=None,help='Optional exact official code commit; test only this revision')
    p.add_argument('--checkpoint',default=None,help='Existing OFFICIAL checkpoint, required checksum still checked')
    p.add_argument('--max-probes',type=int,default=12)
    a=p.parse_args()
    if not a.accept_limix_license:
        raise SystemExit(f'Review {LICENSE_URL}, then rerun with --accept-limix-license. No pretrained weights are included in this scaffold.')
    if not Path('pyproject.toml').is_file(): raise SystemExit('Run this script from pfn_ts_lab root')
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise SystemExit('Requested CUDA is unavailable; fix the Torch/driver environment first')
    vendor=Path('vendor').resolve();vendor.mkdir(exist_ok=True)
    ckdir=Path('assets/checkpoints/limix16m').resolve();ckdir.mkdir(parents=True,exist_ok=True)
    manifest_path=ckdir/'manifest.json'
    if manifest_path.exists():
        m=json.loads(manifest_path.read_text())
        if sha256_file(m['checkpoint_path'])!=m['checkpoint_sha256'] or python_source_digest(m['source_root'])!=m['source_sha256']:
            raise SystemExit('Existing installed assets changed. Do not overwrite them while a run is active; move the assets to a backup folder first.')
        print('Verified existing installation. No update performed.');return
    checkpoint=Path(a.checkpoint).resolve() if a.checkpoint else ckdir/'LimiX-16M.ckpt'
    if not checkpoint.exists(): download(MODEL_URL,checkpoint)
    if sha256_file(checkpoint)!=MODEL_SHA:
        raise SystemExit('Official 16M checkpoint checksum mismatch. Refusing to load or patch it.')
    if not (ckdir/'LICENSE.txt').exists(): download(LICENSE_URL,ckdir/'LICENSE.txt')
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    config=ckpt.get('config',{})
    if not config or 'state_dict' not in ckpt: raise SystemExit('Unsupported checkpoint schema')
    atomic_json(ckdir/'checkpoint_config_keys.json',{'keys':sorted(config),'checkpoint_sha256':MODEL_SHA})
    repo=vendor/'_limix_git'
    if not (repo/'.git').exists(): subprocess.run(['git','clone','--filter=blob:none',REPO,str(repo)],check=True)
    requested=a.revision or REVIEWED_TIP
    tip=git(repo,'rev-parse',requested).stdout.strip()
    # Main changed architecture schema. Walk only OFFICIAL ancestor revisions whose
    # loader/model changed, selecting by schema+strict load instead of manual defaults.
    history=[] if a.revision else git(repo,'log','--first-parent','--format=%H',tip,'--',
                                   'utils/loading.py','model/loading.py','model/transformer.py',
                                   'model/v1_0/loading.py').stdout.splitlines()
    candidates=list(dict.fromkeys([tip,*history]))
    tested=[];skipped=[];seen_signatures=set();candidate=vendor/'_limix_candidate';final=vendor/'limix'
    if final.exists(): raise SystemExit('vendor/limix already exists without a manifest. Move it to a backup location; refusing overwrite.')
    for revision in candidates:
        loader=get_text(repo,revision,'model/v1_0/loading.py') or get_text(repo,revision,'utils/loading.py')
        transformer=get_text(repo,revision,'model/v1_0/transformer.py') or get_text(repo,revision,'model/transformer.py')
        signature=hashlib.sha256((loader+transformer).encode()).hexdigest()
        if signature in seen_signatures: continue
        seen_signatures.add(signature)
        required=set(re.findall(r"\bconfig\[['\"]([^'\"]+)['\"]\]",loader))
        missing=required-set(config)
        if missing:
            skipped.append({'revision':revision,'missing_checkpoint_keys':sorted(missing)});continue
        if not loader or not transformer: continue
        if len(tested)>=a.max_probes: break
        export_revision(repo,revision,candidate)
        report=ckdir/f'probe_{revision[:12]}.json'
        logfile=ckdir/f'probe_{revision[:12]}.log'
        print(f'Testing official source {revision[:12]}: strict weights + backward',flush=True)
        with logfile.open('w') as log:
            proc=subprocess.run([sys.executable,'-m','pfn_ts.backbones.probe','--source',str(candidate),
                                 '--checkpoint',str(checkpoint),'--device',a.device,'--out',str(report)],
                                stdout=log,stderr=subprocess.STDOUT)
        result=json.loads(report.read_text()) if report.exists() else {'status':'failed','error':'Import/runtime failed; see log'}
        tested.append({'revision':revision,'report':str(report),'log':str(logfile),**result})
        if proc.returncode==0 and result.get('status')=='passed':
            candidate.rename(final)
            manifest={'adapter_schema':1,'repository':REPO,'reviewed_tip':tip,'code_revision':revision,
                      'source_root':str(final),'source_sha256':python_source_digest(final),
                      'checkpoint_path':str(checkpoint),'checkpoint_sha256':MODEL_SHA,'checkpoint_url':MODEL_URL,
                      'license_path':str(ckdir/'LICENSE.txt'),'probe':result,
                      'kernel':'PyTorch SDPA compatibility; no FlashAttention build required',
                      'architecture_defaults_guessed':False,'strict_weights':True}
            atomic_json(manifest_path,manifest)
            atomic_json(ckdir/'resolution_report.json',{'skipped':skipped,'tested':tested,'selected':revision})
            print(f'Installed and verified {revision}. Manifest: {manifest_path}')
            return
        print(f"  Not accepted: {result.get('error')}. Details: {logfile}",flush=True)
    atomic_json(ckdir/'resolution_report.json',{'skipped':skipped,'tested':tested,'selected':None})
    raise SystemExit('No verified compatible revision was found. Training has NOT started. Read resolution_report.json and probe logs. No fallback weights or guessed config were used.')

if __name__=='__main__': main()
