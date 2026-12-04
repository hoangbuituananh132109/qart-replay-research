import json
from pathlib import Path
import modal

ROOT=Path(__file__).parent
app=modal.App('qart-chronological-sft-v1')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=True)
base=modal.Image.debian_slim(python_version='3.11').pip_install_from_requirements(str(ROOT/'requirements.txt'))
image=(base.add_local_dir(str(ROOT/'qart'),'/root/qart')
       .add_local_dir(str(ROOT/'tests'),'/root/tests')
       .add_local_file(str(ROOT/'sft_config.json'),'/root/sft_config.json')
       .add_local_file(str(ROOT/'modal_sft.py'),'/root/experiment_binding.py'))


@app.function(image=image,volumes={'/data':volume},cpu=4,memory=8192,timeout=900,retries=0,max_containers=1,scaledown_window=2)
def gate():
    import subprocess,sys
    from qart.core import read_json,atomic_json,sha256
    from qart.sft_data import prepare_sft
    result=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',capture_output=True,text=True)
    print(result.stdout,result.stderr,flush=True)
    if result.returncode: raise RuntimeError('SFT CPU tests failed')
    manifest=prepare_sft(Path('/data'),read_json('/root/sft_config.json'))
    receipt={'status':'PASS','tests':result.stdout.strip(),
             'manifest_sha256':sha256('/data/sft_prepared/manifest.json'),
             'source_sha256':{p.name:sha256(p) for p in Path('/root/qart').glob('*.py')},
             'binding_sha256':sha256('/root/experiment_binding.py'),
             'selected_records':manifest['selected_records'],'completion_tokens':manifest['completion_tokens'],
             'cap_positive':manifest['cap_positive'],'source_steps':len(manifest['batches'])}
    atomic_json('/data/sft_prepared/gate.json',receipt)
    volume.commit()
    return receipt


@app.function(image=image,volumes={'/data':volume},gpu='L40S',cpu=4,memory=49152,timeout=4500,
              retries=0,max_containers=1,scaledown_window=2)
def train_sft(run_id:str):
    from qart.sft_trainer import run_sft
    return run_sft(Path('/data'),run_id,volume.commit)


@app.local_entrypoint()
def main(action:str='gate',run_id:str=''):
    if action=='gate':
        print(json.dumps(gate.remote(),indent=2))
    elif action=='train':
        if not run_id: raise ValueError('unique run-id required')
        print(json.dumps(train_sft.remote(run_id),indent=2))
    else:
        raise ValueError(action)
