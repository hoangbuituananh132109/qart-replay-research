import json
import os
from pathlib import Path
import modal

ROOT = Path(__file__).parent
app = modal.App('qart-bf16-collector-v1')
volume = modal.Volume.from_name('qart-bf16-20261204', create_if_missing=True)
base = modal.Image.debian_slim(python_version='3.11').pip_install_from_requirements(str(ROOT/'requirements.txt'))
image = base.add_local_dir(str(ROOT/'qart'), '/root/qart').add_local_dir(str(ROOT/'tests'), '/root/tests').add_local_file(str(ROOT/'config.json'), '/root/config.json')


@app.function(image=image, volumes={'/data': volume}, cpu=4, memory=16384, timeout=3600, retries=0, max_containers=1)
def prepare():
    import subprocess
    import sys
    from qart.prepare import prepare_all
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '/root/tests'], cwd='/root', capture_output=True, text=True)
    print(result.stdout, result.stderr, flush=True)
    if result.returncode:
        raise RuntimeError('CPU gate failed')
    out = prepare_all(Path('/data'), Path('/root/config.json'))
    from qart.core import atomic_json, sha256
    atomic_json('/data/prepared/cpu_gate.json', {'status':'PASS','tests':result.stdout.strip(),
        'manifest':out['manifest_sha256'],
        'source_sha256':{p.name:sha256(p) for p in Path('/root/qart').glob('*.py')}})
    volume.commit()
    return out


@app.function(image=image, volumes={'/data': volume}, cpu=4, memory=4096, timeout=600, retries=0, max_containers=1, scaledown_window=2)
def cpu_gate():
    import subprocess
    import sys
    result = subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',capture_output=True,text=True)
    print(result.stdout,result.stderr,flush=True)
    if result.returncode:
        raise RuntimeError('CPU gate failed')
    from qart.core import read_json, sha256
    meta = read_json('/data/prepared/metadata.json')
    result_meta = {'status':'PASS','tests':result.stdout.strip(),'manifest':meta['manifest_sha256'],
                   'source_sha256':{p.name:sha256(p) for p in Path('/root/qart').glob('*.py')},
                   'prompt_max':{name:max(len(r['prompt_token_ids']) for r in read_json(f'/data/prepared/{name}.json'))
                                 for name in ('train','dev','math500')}}
    from qart.core import atomic_json
    atomic_json('/data/prepared/cpu_gate.json',result_meta)
    volume.commit()
    return result_meta


@app.function(image=image, volumes={'/data': volume}, gpu='L40S', cpu=4, memory=49152, timeout=32400, retries=0, max_containers=1, scaledown_window=2)
def train(run_id: str):
    from qart.trainer import run
    return run(Path('/data'), run_id, volume.commit)


@app.function(image=image, volumes={'/data': volume}, cpu=0.5, memory=512, timeout=60, retries=0, max_containers=1, scaledown_window=2)
def status(run_id: str):
    volume.reload()
    folder = Path('/data/runs')/run_id
    out = {}
    for name in ('status.json','report.json','attempt.json'):
        p = folder/name
        if p.exists():
            out[name] = json.loads(p.read_text())
    p = folder/'metrics.jsonl'
    if p.exists():
        out['last_metrics'] = [json.loads(x) for x in p.read_text().splitlines()[-5:]]
    return out


@app.local_entrypoint()
def main(action: str = 'prepare', run_id: str = ''):
    if action == 'prepare':
        print(json.dumps(prepare.remote(), indent=2))
    elif action == 'gate':
        print(json.dumps(cpu_gate.remote(), indent=2))
    elif action == 'train':
        if not run_id:
            raise ValueError('provide unique --run-id')
        print(json.dumps(train.remote(run_id), indent=2))
    elif action == 'status':
        print(json.dumps(status.remote(run_id), indent=2))
    else:
        raise ValueError(action)
