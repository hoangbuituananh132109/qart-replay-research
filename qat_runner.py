"""CPU gate and single-GPU orchestration for NVFP4-forward chronological SFT."""
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from qart.core import atomic_json,read_json,sha256,append_jsonl
from quant_tools import SOURCE_RUN,gpu_snapshot,stop_process,serve_variant

SFT_RUN='qart-rs-bf16-s42-20261204-a01'
PTQ_RUN='qart-ptq-c0-nvfp4-s42-20261204-a01'
FILES=('qat_support.py','qat_train.py','qat_runner.py','qat_binding.py','quant_tools.py','audit_sft_history.py')


def code_hashes():
    return {str(p):sha256(p) for p in [*(Path('/root')/f for f in FILES),*sorted(Path('/root/qart').glob('*.py'))]}


def gate(root):
    import importlib.metadata as metadata
    import inspect
    import unittest
    import modelopt.torch.quantization as mtq
    import modelopt.torch.opt as mto
    from qart.sft_data import load_selected
    suite=unittest.defaultTestLoader.discover('/root/tests',pattern='test_qat_support.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    import runpy
    tests=runpy.run_path('/root/tests/test_torch.py')
    selected=('test_sft_mask_and_global_microbatch_denominator',
              'test_sft_completion_only_matches_direct_causal_cross_entropy')
    for name in selected:tests[name]();print('CPU_OBJECTIVE_PASS',name,flush=True)
    manifest=read_json(root/'sft_prepared/manifest.json')
    assert sha256(root/'sft_prepared/manifest.json')==read_json(root/'sft_prepared/gate.json')['manifest_sha256']
    assert manifest['config']['epochs']==1 and manifest['config']['shuffle'] is False
    counts=[load_selected(root/'runs'/SOURCE_RUN,batch) for batch in manifest['batches']]
    assert sum(map(len,counts))==1845 and sum(b['tokens'] for b in manifest['batches'])==868424
    assert len(counts)==50
    calibration=read_json(root/'quant_prepared/manifest.json')
    assert sha256(root/'quant_prepared/manifest.json')==read_json(root/'quant_prepared/gate.json')['manifest_sha256']
    assert calibration['source_run']==manifest['source_run']==SOURCE_RUN
    assert json.loads(json.dumps(mtq.NVFP4_DEFAULT_CFG))==read_json(root/'quant_prepared/gate.json')['quant_config']
    # Only model/config files are needed for serving; no 18GB optimizer re-read.
    for checkpoint in (Path(manifest['initial_checkpoint']),root/'runs'/SFT_RUN/'checkpoints/step_0050'):
        receipt=read_json(checkpoint/'COMPLETE.json')
        for name,info in receipt['files'].items():
            if name.endswith('.safetensors') or name=='config.json':assert sha256(checkpoint/name)==info['sha256'],name
    source=root/'runs'/SOURCE_RUN
    for name in ('dev','math500'):
        assert sha256(source/f'{name}.json')==calibration['dataset_sha256'][name]
    ptq=root/'quant_runs'/PTQ_RUN
    assert read_json(ptq/'report.json')['status']=='COMPLETE'
    target=root/'qat_prepared';target.mkdir(exist_ok=True)
    atomic_json(target/'sft_manifest.json',manifest)
    atomic_json(target/'calibration_manifest.json',calibration)
    receipt={'status':'PASS','tests':{'qat_contracts':result.testsRun,'sft_objective':list(selected)},
             'code_hashes':code_hashes(),'manifest_sha256':sha256(target/'sft_manifest.json'),
             'calibration_manifest_sha256':sha256(target/'calibration_manifest.json'),
             'ptq_report_sha256':sha256(ptq/'report.json'),
             'packages':{n:metadata.version(n) for n in ('torch','transformers','vllm','nvidia-modelopt','math-verify')},
             'modelopt_save_signature':str(inspect.signature(mto.save)),
             'calibration_records':len(calibration['calibration']),'training_records':1845,'training_tokens':868424}
    atomic_json(target/'gate.json',receipt);print('QAT_CPU_GATE_PASS',json.dumps(receipt),flush=True)


def run(root,run_id):
    gate_info=read_json(root/'qat_prepared/gate.json')
    assert gate_info['status']=='PASS' and gate_info['code_hashes']==code_hashes()
    for name,key in [('sft_manifest','manifest_sha256'),('calibration_manifest','calibration_manifest_sha256')]:
        assert sha256(root/'qat_prepared'/f'{name}.json')==gate_info[key]
    folder=root/'qat_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();done=threading.Event();state={'status':'STARTED'};active=None
    def progress(phase,**fields):
        if time.monotonic()-start>3300:raise TimeoutError('global QAT deadline')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**fields)
        atomic_json(folder/'status.json',state)
    def resources():
        while not done.wait(10):
            append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    progress('initialize')
    probe=gpu_snapshot();assert 'B200' in probe['gpu_csv']
    atomic_json(folder/'attempt.json',{'run_id':run_id,'utc':time.time(),'task_id':os.getenv('MODAL_TASK_ID'),**probe})
    atomic_json(folder/'cpu_gate.json',gate_info)
    atomic_json(folder/'manifest.json',read_json(root/'qat_prepared/sft_manifest.json'))
    atomic_json(folder/'calibration_manifest.json',read_json(root/'qat_prepared/calibration_manifest.json'))
    for cmd,name in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/name).write_text(p.stdout+p.stderr)
    import importlib.metadata as metadata
    atomic_json(folder/'packages.json',{n:metadata.version(n) for n in ('torch','transformers','vllm','nvidia-modelopt','math-verify')})
    watcher=threading.Thread(target=resources,daemon=True);watcher.start()
    report={'run_id':run_id,'status':'STARTED','variants':{}}
    def execute(cmd,log_path,timeout):
        nonlocal active
        stamp=time.monotonic();log=log_path.open('w',buffering=1)
        active=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        def drain():
            for line in active.stdout:log.write(line);print(line.rstrip(),flush=True)
        thread=threading.Thread(target=drain,daemon=True);thread.start()
        try:
            while active.poll() is None:
                if time.monotonic()-stamp>timeout or time.monotonic()-start>3300:raise TimeoutError(str(cmd))
                time.sleep(3)
            if active.returncode:raise RuntimeError(f'child failed {active.returncode}, see {log_path.name}')
        finally:
            stop_process(active);thread.join(timeout=10);log.close();active=None
    try:
        progress('qat_training')
        execute([sys.executable,'/root/qat_train.py',str(folder)],folder/'train.log',2700)
        train=read_json(folder/'train_report.json');assert train['status']=='TRAIN_COMPLETE'
        from audit_sft_history import audit
        history=audit(folder,root/'runs'/SOURCE_RUN);assert history['status']=='PASS'
        report['train']=train;report['history_validation']=history
        progress('prepare_bf16_sft_ptq')
        calibration=read_json(folder/'calibration_manifest.json')
        calibration['initial']=str(root/'runs'/SFT_RUN/'checkpoints/step_0050')
        control=folder/'bf16_sft_ptq';control.mkdir()
        atomic_json(control/'manifest.json',calibration)
        execute([sys.executable,'/root/quant_tools.py','quantize',str(control/'manifest.json'),str(control/'nvfp4_checkpoint')],
                control/'quant.log',600)
        source=root/'runs'/SOURCE_RUN
        for name,model,kind in [('sft_bf16',Path(calibration['initial']),'bf16'),
                                 ('sft_bf16_ptq',control/'nvfp4_checkpoint','nvfp4'),
                                 ('sft_nvfp4_forward',folder/'nvfp4_checkpoint','nvfp4')]:
            progress('serve_'+name)
            report['variants'][name]=serve_variant(model,calibration['tokenizer'],source,folder/name,kind,progress)
            atomic_json(folder/'partial_report.json',report)
        reference=root/'quant_runs'/PTQ_RUN/'report.json'
        assert sha256(reference)==gate_info['ptq_report_sha256']
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,
                      original_bf16=read_json(reference)['bf16'],original_ptq=read_json(reference)['nvfp4'],
                      no_training_generation=True,gpu=gpu_snapshot())
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
        return report
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:stop_process(active);done.set();watcher.join(timeout=10)


if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
