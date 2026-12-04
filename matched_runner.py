"""Exact CPU preparation and single-GPU matched control orchestration."""
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from qart.core import read_json,atomic_json,sha256,append_jsonl,put_immutable
from quant_tools import SOURCE_RUN,gpu_snapshot,stop_process,serve_variant

PREP='matched_prepared_20261204_a01'
QAT_RUN='qart-sft-nvfp4-s42-20261204-a01'
PACKAGES=('torch','transformers','vllm','nvidia-modelopt','math-verify')


def hashes():
    paths=[*(Path('/root')/n for n in ('matched_runner.py','matched_control_train.py','matched_binding.py',
                                    'qat_support.py','quant_tools.py','audit_sft_history.py')),
           *sorted(Path('/root/qart').glob('*.py'))]
    return {str(p):sha256(p) for p in paths}


def probe(root):
    import inspect
    import torch
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    cp=root/'qat_runs'/QAT_RUN/'checkpoints/step_0050/modelopt_model.pt'
    state=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
    print(json.dumps({'keys':list(state),'types':{k:str(type(v)) for k,v in state.items()},
        'restore_signature':str(inspect.signature(mto.restore)),
        'disable_signature':str(inspect.signature(mtq.disable_quantizer)),
        'restore_source':inspect.getsource(mto.restore)[:8000]},default=str),flush=True)


def export_qat_off(root,target,initial,tokenizer_path):
    import gc
    import torch
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.nn import TensorQuantizer
    from transformers import AutoModelForCausalLM,AutoConfig,AutoTokenizer
    checkpoint=root/'qat_runs'/QAT_RUN/'checkpoints/step_0050'
    receipt=read_json(checkpoint/'COMPLETE.json');assert receipt['step']==50
    path=checkpoint/'modelopt_model.pt';assert sha256(path)==receipt['files'][path.name]['sha256']
    destination=target/'qat_off_bf16_checkpoint'
    assert not destination.exists(),'CPU export already exists; preserve it, do not overwrite'
    torch.set_num_threads(4)
    restored=AutoModelForCausalLM.from_pretrained(initial,local_files_only=True,torch_dtype=torch.bfloat16,
                                                attn_implementation='sdpa').eval()
    restored=mto.restore(restored,path)
    quantizers=[q for q in restored.modules() if isinstance(q,TensorQuantizer)]
    before=sum(q.is_enabled for q in quantizers);assert before==392
    mtq.disable_quantizer(restored,'*')
    assert not any(q.is_enabled for q in quantizers)
    cfg=AutoConfig.from_pretrained(initial,local_files_only=True)
    assert not getattr(cfg,'quantization_config',None)
    clean=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    full=restored.state_dict();clean_keys=list(clean.state_dict())
    clean.load_state_dict({name:full[name] for name in clean_keys},strict=True)
    assert not any(isinstance(m,TensorQuantizer) for m in clean.modules())
    for name,p in clean.named_parameters():
        assert p.dtype==torch.bfloat16 and torch.equal(p,dict(restored.named_parameters())[name]),name
    ids=torch.tensor([[9707,0,198,785,220,17,10,17,28,19]])
    with torch.inference_mode():
        a=restored(input_ids=ids,use_cache=False).logits
        b=clean(input_ids=ids,use_cache=False).logits
    delta=float((a.float()-b.float()).abs().max())
    assert torch.equal(a,b),('disabled QDQ != clean BF16',delta)
    destination.mkdir()
    clean.save_pretrained(destination,safe_serialization=True,max_shard_size='2GB')
    AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True).save_pretrained(destination)
    exported=read_json(destination/'config.json')
    assert not exported.get('quantization_config') and not (destination/'hf_quant_config.json').exists()
    result={'status':'PASS','source_run':QAT_RUN,'source_step':50,'source_checkpoint_sha256':sha256(path),
            'source':'full ModelOpt BF16 learned parameters, not dequantized packed FP4',
            'quantizers_disabled':before,'clean_parameter_equality':'bitwise','cpu_forward_max_abs_error':delta,
            'path':str(destination),'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}
                                            for p in destination.iterdir() if p.is_file()}}
    put_immutable(destination/'COMPLETE.json',result)
    del restored,clean,full,a,b;gc.collect()
    return result


def gate(root):
    import importlib.metadata as metadata
    import runpy
    from qart.sft_data import load_selected
    old=root/'qat_runs'/QAT_RUN
    prior=read_json(old/'cpu_gate.json');packages={n:metadata.version(n) for n in PACKAGES}
    assert packages==prior['packages'],packages
    unchanged=[*Path('/root/qart').glob('*.py'),Path('/root/quant_tools.py'),Path('/root/qat_support.py'),Path('/root/audit_sft_history.py')]
    assert all(sha256(p)==prior['code_hashes'][str(p)] for p in unchanged)
    tests=runpy.run_path('/root/tests/test_torch.py')
    selected=('test_sft_mask_and_global_microbatch_denominator','test_sft_completion_only_matches_direct_causal_cross_entropy')
    for n in selected:tests[n]();print('CPU_OBJECTIVE_PASS',n,flush=True)
    manifest=read_json(old/'manifest.json');calibration=read_json(old/'calibration_manifest.json')
    assert sha256(old/'manifest.json')==prior['manifest_sha256']
    assert sha256(old/'calibration_manifest.json')==prior['calibration_manifest_sha256']
    assert manifest['config']['shuffle'] is False and manifest['config']['epochs']==1
    batches=[load_selected(root/'runs'/SOURCE_RUN,b) for b in manifest['batches']]
    assert len(batches)==50 and sum(map(len,batches))==1845
    assert sum(b['tokens'] for b in manifest['batches'])==868424
    assert len(calibration['calibration'])==128 and calibration['calibration_tokens']==78591
    assert manifest['source_run']==calibration['source_run']==SOURCE_RUN
    for split in ('dev','math500'):
        assert sha256(root/'runs'/SOURCE_RUN/f'{split}.json')==calibration['dataset_sha256'][split]
    initial=Path(manifest['initial_checkpoint'])
    for name,info in read_json(initial/'COMPLETE.json')['files'].items():
        if name.endswith('.safetensors') or name=='config.json':assert sha256(initial/name)==info['sha256']
    target=root/PREP;target.mkdir(exist_ok=True)
    atomic_json(target/'manifest.json',manifest);atomic_json(target/'calibration_manifest.json',calibration)
    off=export_qat_off(root,target,initial,calibration['tokenizer'])
    result={'status':'PASS','code_hashes':hashes(),'packages':packages,'objective_tests':list(selected),
            'manifest_sha256':sha256(target/'manifest.json'),'calibration_manifest_sha256':sha256(target/'calibration_manifest.json'),
            'qat_off_export':off,'records':1845,'tokens':868424,'steps':50}
    atomic_json(target/'gate.json',result);print('MATCHED_CPU_GATE_PASS',json.dumps(result),flush=True)


def run(root,run_id):
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_id):raise ValueError('run ID')
    gate_info=read_json(root/PREP/'gate.json');assert gate_info['status']=='PASS' and gate_info['code_hashes']==hashes()
    assert sha256(root/PREP/'manifest.json')==gate_info['manifest_sha256']
    assert sha256(root/PREP/'calibration_manifest.json')==gate_info['calibration_manifest_sha256']
    folder=root/'qat_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    for name in ('manifest.json','calibration_manifest.json','gate.json'):
        atomic_json(folder/('cpu_gate.json' if name=='gate.json' else name),read_json(root/PREP/name))
    atomic_json(folder/'qat_off_export.json',gate_info['qat_off_export'])
    start=time.monotonic();done=threading.Event();active=None;state={'status':'STARTED'}
    def progress(phase,**fields):
        if phase not in ('FAIL','COMPLETE') and time.monotonic()-start>3300:raise TimeoutError('matched global guard')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**fields)
        atomic_json(folder/'status.json',state)
    def resources():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    progress('initialize');probe=gpu_snapshot();assert 'B200' in probe['gpu_csv']
    atomic_json(folder/'attempt.json',{'run_id':run_id,'utc':time.time(),'task_id':os.getenv('MODAL_TASK_ID'),**probe})
    for cmd,name in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/name).write_text(p.stdout+p.stderr)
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
            if active.returncode:raise RuntimeError(f'child failed {active.returncode}; {log_path.name}')
        finally:stop_process(active);thread.join(timeout=10);log.close();active=None
    try:
        progress('matched_bf16_training')
        execute([sys.executable,'/root/matched_control_train.py',str(folder)],folder/'train.log',2400)
        train=read_json(folder/'train_report.json');assert train['status']=='TRAIN_COMPLETE'
        from audit_sft_history import audit
        report['history_validation']=audit(folder,root/'runs'/SOURCE_RUN);report['train']=train
        calibration=read_json(folder/'calibration_manifest.json');calibration['initial']=str(folder/'checkpoints/step_0050')
        control=folder/'bf16_sft_ptq';control.mkdir();atomic_json(control/'manifest.json',calibration)
        progress('matched_bf16_ptq')
        execute([sys.executable,'/root/quant_tools.py','quantize',str(control/'manifest.json'),str(control/'nvfp4_checkpoint')],
                control/'quant.log',600)
        source=root/'runs'/SOURCE_RUN
        for name,model,kind in [('matched_sft_bf16',Path(calibration['initial']),'bf16'),
                                 ('matched_sft_ptq',control/'nvfp4_checkpoint','nvfp4'),
                                 ('qat_qdq_off_bf16',Path(gate_info['qat_off_export']['path']),'bf16')]:
            def callback(phase,**fields):progress(name+':'+phase,**fields)
            report['variants'][name]=serve_variant(model,calibration['tokenizer'],source,folder/name,kind,callback)
            atomic_json(folder/'partial_report.json',report)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,gpu=gpu_snapshot(),no_training_generation=True)
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:stop_process(active);done.set();watcher.join(timeout=10)


if __name__=='__main__':
    if sys.argv[1]=='probe':probe(Path(sys.argv[2]))
    elif sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
