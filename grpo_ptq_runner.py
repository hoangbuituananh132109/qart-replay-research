"""Only quantization and evaluation; reuses existing final GRPO weights."""
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from qart.core import read_json,atomic_json,sha256,append_jsonl
from quant_tools import SOURCE_RUN,gpu_snapshot,stop_process,serve_variant


def hashes():
    return {p:sha256('/root/'+p) for p in ('grpo_ptq_runner.py','grpo_binding.py','quant_tools.py','qart/core.py')}


def gate(root):
    import importlib.metadata as metadata
    source=root/'runs'/SOURCE_RUN
    report=read_json(source/'report.json')
    assert report['status']=='COMPLETE' and report['optimizer_steps']==50
    checkpoint=source/'checkpoints/step_0050'
    receipt=read_json(checkpoint/'COMPLETE.json');assert receipt['step']==50
    for name,info in receipt['files'].items():
        if name.endswith('.safetensors') or name=='config.json':assert sha256(checkpoint/name)==info['sha256'],name
    prior_gate=read_json(root/'quant_prepared/gate.json')
    assert sha256('/root/quant_tools.py')==prior_gate['code_sha256']
    assert sha256('/root/qart/core.py')==prior_gate['core_sha256']
    packages={name:metadata.version(name) for name in prior_gate['packages']}
    assert packages==prior_gate['packages'],packages
    calibration=read_json(root/'quant_prepared/manifest.json')
    assert sha256(root/'quant_prepared/manifest.json')==prior_gate['manifest_sha256']
    assert calibration['source_run']==SOURCE_RUN and len(calibration['calibration'])==128
    for split in ('dev','math500'):
        assert sha256(source/f'{split}.json')==calibration['dataset_sha256'][split]
    calibration['initial']=str(checkpoint)
    calibration['checkpoint_receipt_sha256']=sha256(checkpoint/'COMPLETE.json')
    target=root/'grpo_ptq_prepared';target.mkdir(exist_ok=True)
    atomic_json(target/'manifest.json',calibration)
    result={'status':'PASS','source_run':SOURCE_RUN,'source_step':50,'code_hashes':hashes(),
            'manifest_sha256':sha256(target/'manifest.json'),'packages':packages,
            'calibration_records':128,'calibration_tokens':calibration['calibration_tokens'],
            'no_training':True}
    atomic_json(target/'gate.json',result);print(json.dumps(result),flush=True)


def run(root,run_id):
    receipt=read_json(root/'grpo_ptq_prepared/gate.json')
    assert receipt['status']=='PASS' and receipt['code_hashes']==hashes()
    manifest_path=root/'grpo_ptq_prepared/manifest.json'
    assert sha256(manifest_path)==receipt['manifest_sha256']
    manifest=read_json(manifest_path)
    folder=root/'quant_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();done=threading.Event();proc=None;state={'status':'STARTED'}
    def progress(phase,**fields):
        if time.monotonic()-start>1380:raise TimeoutError('GRPO PTQ global deadline')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**fields)
        atomic_json(folder/'status.json',state)
    def monitor():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    progress('initialize');gpu=gpu_snapshot();assert 'B200' in gpu['gpu_csv']
    atomic_json(folder/'attempt.json',{'run_id':run_id,'task_id':os.getenv('MODAL_TASK_ID'),'utc':time.time(),**gpu})
    atomic_json(folder/'cpu_gate.json',receipt);atomic_json(folder/'manifest.json',manifest)
    for cmd,name in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/name).write_text(p.stdout+p.stderr)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    report={'run_id':run_id,'source_run':SOURCE_RUN,'source_step':50,'status':'STARTED','no_training':True}
    try:
        progress('quantizing_grpo_step50')
        log=(folder/'quant.log').open('w',buffering=1)
        proc=subprocess.Popen([sys.executable,'/root/quant_tools.py','quantize',str(manifest_path),str(folder/'nvfp4_checkpoint')],
                               stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>600:raise TimeoutError('GRPO PTQ >10min')
                time.sleep(3)
            if proc.returncode:raise RuntimeError('GRPO PTQ failed; see quant.log')
        finally:stop_process(proc);log.close();proc=None
        source=root/'runs'/SOURCE_RUN
        for name,model,kind in [('grpo_bf16',Path(manifest['initial']),'bf16'),
                               ('grpo_ptq',folder/'nvfp4_checkpoint','nvfp4')]:
            def variant_progress(phase,**fields):progress(name+':'+phase,**fields)
            report[name]=serve_variant(model,manifest['tokenizer'],source,folder/name,kind,variant_progress)
            atomic_json(folder/'partial_report.json',report)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,gpu=gpu_snapshot())
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:stop_process(proc);done.set();thread.join(timeout=10)


if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
