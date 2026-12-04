"""Chronological NVFP4-forward SFT, then native packed vLLM CC500 evaluation."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).parent
app=modal.App('qart-chronological-nvfp4-forward-sft')
volume=modal.Volume.from_name('qart-bf16-20261204',create_if_missing=False)
base=(modal.Image.from_registry('vllm/vllm-openai:v0.33.0',add_python='3.12').entrypoint([])
      .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
      .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
      .env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
            'DO_NOT_TRACK':'1','VLLM_NO_USAGE_STATS':'1','PYTHONPATH':'/root'}))
image=(base.add_local_dir(str(ROOT/'qart'),'/root/qart')
       .add_local_dir(str(ROOT/'tests'),'/root/tests')
       .add_local_file(str(ROOT/'qat_support.py'),'/root/qat_support.py')
       .add_local_file(str(ROOT/'qat_train.py'),'/root/qat_train.py')
       .add_local_file(str(ROOT/'qat_runner.py'),'/root/qat_runner.py')
       .add_local_file(str(ROOT/'quant_tools.py'),'/root/quant_tools.py')
       .add_local_file(str(ROOT/'audit_sft_history.py'),'/root/audit_sft_history.py')
       .add_local_file(str(ROOT/'modal_qat.py'),'/root/qat_binding.py'))


@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,max_containers=1,scaledown_window=2)
def cpu_probe():
    import subprocess
    code='''import inspect,json,modelopt.torch.opt as mto
from modelopt.torch.quantization.nn import TensorQuantizer
print(json.dumps({'save':str(inspect.signature(mto.save)), 'restore':str(inspect.signature(mto.restore)),
'modelopt_state':hasattr(mto,'modelopt_state'), 'disable_calib':hasattr(TensorQuantizer,'disable_calib')}))
'''
    info=subprocess.run(['/usr/bin/python3','-c',code],capture_output=True,text=True,timeout=180)
    test=subprocess.run(['/usr/bin/python3','-m','unittest','discover','-s','/root/tests','-p','test_qat_support.py','-v'],
                        capture_output=True,text=True,cwd='/root',timeout=180)
    result={'info_rc':info.returncode,'info':info.stdout,'info_err':info.stderr,
            'test_rc':test.returncode,'tests':test.stdout+test.stderr}
    print(json.dumps(result,indent=2),flush=True)
    return result


@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,max_containers=1,
              scaledown_window=2,volumes={'/data':volume})
def cpu_gate():
    import subprocess
    p=subprocess.run(['/usr/bin/python3','/root/qat_runner.py','gate','/data'],cwd='/root',
                     capture_output=True,text=True,timeout=500)
    print(p.stdout,p.stderr,flush=True);volume.commit()
    if p.returncode:raise RuntimeError('QAT CPU gate failed')
    return json.loads(Path('/data/qat_prepared/gate.json').read_text())


@app.function(image=image,gpu='B200',cpu=8,memory=65536,timeout=3600,retries=0,
              max_containers=1,scaledown_window=2,volumes={'/data':volume})
def train_and_eval(run_id:str):
    import subprocess,time,os,signal
    p=subprocess.Popen(['/usr/bin/python3','/root/qat_runner.py','run','/data',run_id],cwd='/root',start_new_session=True)
    try:
        while p.poll() is None:time.sleep(10);volume.commit()
        if p.returncode:raise RuntimeError(f'QAT worker exited {p.returncode}')
        return json.loads((Path('/data/qat_runs')/run_id/'report.json').read_text())
    finally:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        volume.commit()


@app.local_entrypoint()
def main(action:str='probe',run_id:str=''):
    if action=='probe': print(json.dumps(cpu_probe.remote(),indent=2))
    elif action=='gate':print(json.dumps(cpu_gate.remote(),indent=2))
    elif action=='run':
        if not run_id:raise ValueError('unique run id required')
        print(json.dumps(train_and_eval.remote(run_id),indent=2))
    else: raise ValueError(action)
