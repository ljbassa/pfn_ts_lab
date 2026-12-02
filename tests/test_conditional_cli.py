"""Exercise the opt-in launcher, manifests and study boundaries on CPU."""
import json
from pathlib import Path
import subprocess
import sys

from test_conditional_training import fixture_config

ROOT=Path(__file__).resolve().parents[1]


def test_launcher_smoke_validate_and_cross_study_resume_rejection(tmp_path):
    cfg=fixture_config(tmp_path)
    config=tmp_path/'config.json'
    config.write_text(json.dumps(cfg))
    command=[sys.executable,str(ROOT/'scripts/run_conditional_events.py'),
        '--config',str(config),'--output-root',str(tmp_path/'runs'),
        '--device','cpu','--family','observed_hold','--profile','smoke']
    result=subprocess.run(command+['--stage','smoke'],cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    run=tmp_path/'runs/conditional_event_v1/smoke/original_unconditional/observed_hold/conditional/seed_0'
    manifest=json.loads((run/'run_manifest.json').read_text())
    assert manifest['global_update']==2
    assert manifest['initial_frontend_sha256'] and manifest['best_checkpoint_sha256']
    assert manifest['data']['channel_mix']==[7,16]
    result=subprocess.run(command+['--stage','validate'],cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    metrics=json.loads((run/'conditional_validation.json').read_text())
    assert 'conditional_event_diagnostics' in metrics['synthetic']
    result=subprocess.run(command+['--stage','train','--mode','off','--resume',str(run/'last.pt')],
        cwd=ROOT,text=True,capture_output=True)
    assert result.returncode!=0 and 'SAME run directory' in result.stderr
    result=subprocess.run(command+['--stage','validate','--mode','off','--checkpoint',str(run/'best.pt')],
        cwd=ROOT,text=True,capture_output=True)
    assert result.returncode!=0 and 'does not match' in result.stderr
