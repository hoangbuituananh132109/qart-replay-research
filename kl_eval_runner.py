"""Resume evaluation only; never invokes training or model conversion."""
import json,os,subprocess,sys,threading,time,traceback
from pathlib import Path
TRAIN='qart-replay-kl-final-s42-20261204-a01'
BASELINE='qart-sft-nvfp4-s42-20261204-a01'
SOURCE='qart-bf16-s42-20261204-a03'
PREP='kl_eval_prepared_20261204_a01'

def validate_resume(train,fidelity,baseline):
    assert train['status']=='TRAIN_COMPLETE'
    assert (train['optimizer_steps'],train['consumed_records'],train['completion_tokens'])==(50,1845,868424)
    assert train['teacher_parameters_unchanged'] and train['teacher_gradients_absent']
    assert train['teacher_parameter_digest_before']==train['teacher_parameter_digest_after']
    assert train['frozen_calibration_digest']==baseline['frozen_calibration_digest']
    assert train['export_dtype_counts']['U8']==train['export_dtype_counts']['F8_E4M3']==196
    assert fidelity['status']=='COMPLETE' and fidelity['clean_export']['status']=='PASS'
    assert fidelity['clean_export']['parameter_equality']=='bitwise' and fidelity['clean_export']['gpu_smoke_logit_error']==0
    return True

def hashes():
    from qart.core import sha256
    files=('kl_eval_runner.py','kl_eval_binding.py','quant_tools.py','recovery_diagnostics.py','fidelity_metrics.py',
           'audit_sft_history.py','kl_runner.py')
    return {str(p):sha256(p) for p in [*(Path('/root')/n for n in files),*sorted(Path('/root/qart').glob('*.py')),
                                     Path('/root/tests/test_kl_eval_resume.py')]}

def gate(root):
    import importlib.metadata as metadata
    import unittest
    from safetensors import safe_open
    from qart.core import read_json,atomic_json,sha256
    from audit_sft_history import audit
    from kl_runner import audit_kl
    suite=unittest.defaultTestLoader.discover('/root/tests',pattern='test_kl_eval_resume.py')
    tests=unittest.TextTestRunner(verbosity=2).run(suite);assert tests.wasSuccessful()
    parent=root/'qat_runs'/TRAIN;baseline=root/'qat_runs'/BASELINE
    train=read_json(parent/'train_report.json');fidelity=read_json(parent/'fidelity/report.json')
    validate_resume(train,fidelity,read_json(baseline/'train_report.json'))
    old_gate=read_json(parent/'cpu_gate.json')
    packages={n:metadata.version(n) for n in old_gate['packages']};assert packages==old_gate['packages']
    for n in ('quant_tools.py','recovery_diagnostics.py','fidelity_metrics.py','audit_sft_history.py','kl_runner.py'):
        assert sha256('/root/'+n)==old_gate['code_hashes']['/root/'+n],n
    for p in Path('/root/qart').glob('*.py'):assert sha256(p)==old_gate['code_hashes'][str(p)]
    for name in ('manifest.json','calibration_manifest.json','objective.json','fidelity_fixture.json'):
        assert sha256(parent/name)==old_gate['input_sha256'][name]
    cp=parent/'checkpoints/step_0050';receipt=read_json(cp/'COMPLETE.json')
    assert receipt['step']==50 and sha256(cp/'modelopt_model.pt')==receipt['files']['modelopt_model.pt']['sha256']
    exports={}
    for kind in ('nvfp4','bf16'):
        path=parent/(kind+'_checkpoint');files={p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in path.iterdir() if p.is_file()}
        if kind=='bf16':
            complete=read_json(path/'COMPLETE.json');assert complete==fidelity['clean_export']
            for name,info in complete['files'].items():assert files[name]==info,name
        else:
            assert read_json(path/'hf_quant_config.json')['quantization']['quant_algo']=='NVFP4'
            counts={}
            for shard in path.glob('*.safetensors'):
                with safe_open(shard,framework='pt') as sf:
                    for key in sf.keys():
                        dtype=sf.get_slice(key).get_dtype();counts[dtype]=counts.get(dtype,0)+1
            assert counts['U8']==counts['F8_E4M3']==196
        exports[kind]={'path':str(path),'files':files}
    target=root/PREP;target.mkdir(exist_ok=True)
    # Audit through new read-only links; leave all paused evidence untouched.
    audit_dir=target/'source_audit';audit_dir.mkdir(exist_ok=True)
    for name in ('manifest.json','sft_steps'):
        link=audit_dir/name
        if not link.exists():link.symlink_to(parent/name,target_is_directory=name=='sft_steps')
    history=audit(audit_dir,root/'runs'/SOURCE);kl=audit_kl(audit_dir)
    calibration=read_json(parent/'calibration_manifest.json')
    for split in ('dev','math500'):assert sha256(root/'runs'/SOURCE/f'{split}.json')==calibration['dataset_sha256'][split]
    artifact_files=('train_report.json','fidelity/report.json','fidelity/bridge_expected.json',
                    'manifest.json','calibration_manifest.json','objective.json','fidelity_fixture.json','cpu_gate.json')
    result={'status':'PASS','eval_only':True,'source_training_run':TRAIN,'code_hashes':hashes(),'packages':packages,
        'source_sha256':{n:sha256(parent/n) for n in artifact_files},'exports':exports,'history_validation':history,
        'kl_validation':kl,'tests':tests.testsRun,'no_training_entrypoint':True}
    atomic_json(target/'gate.json',result)
    print('KL_EVAL_CPU_GATE_PASS',json.dumps({k:v for k,v in result.items() if k not in ('exports','history_validation','kl_validation')}),flush=True)

def run(root,run_id):
    from qart.core import read_json,atomic_json,put_immutable,append_jsonl,sha256
    from quant_tools import gpu_snapshot,serve_variant
    from recovery_diagnostics import native_probe
    assert run_id!=TRAIN and run_id.startswith('qart-kl-eval-') and all(c.isalnum() or c in '-_' for c in run_id)
    info=read_json(root/PREP/'gate.json');assert info['status']=='PASS' and info['code_hashes']==hashes() and info['eval_only']
    parent=root/'qat_runs'/TRAIN
    for n,digest in info['source_sha256'].items():assert sha256(parent/n)==digest
    folder=root/'qat_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    put_immutable(folder/'cpu_gate.json',info)
    start=time.monotonic();done=threading.Event();state={'status':'STARTED'}
    def progress(phase,**fields):
        if phase not in ('COMPLETE','FAIL') and time.monotonic()-start>1000:raise TimeoutError('eval-only global guard')
        state.update(phase=phase,utc=time.time(),wall_s=time.monotonic()-start,**fields);atomic_json(folder/'status.json',state)
    def resources():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    probe=gpu_snapshot();assert 'B200' in probe['gpu_csv']
    put_immutable(folder/'attempt.json',{'run_id':run_id,'source_training_run':TRAIN,'eval_only':True,'utc':time.time(),
        'modal_environment':{k:os.environ[k] for k in ('MODAL_TASK_ID','MODAL_IMAGE_ID','MODAL_FUNCTION_ID') if k in os.environ},**probe})
    for cmd,name in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/name).write_text(p.stdout+p.stderr)
    progress('initialize_eval_only');thread=threading.Thread(target=resources,daemon=True);thread.start()
    report={'status':'STARTED','eval_only':True,'source_training_run':TRAIN,'run_id':run_id,
            'train':read_json(parent/'train_report.json'),'history_validation':info['history_validation'],
            'kl_validation':info['kl_validation'],'variants':{},'native_probes':{},'new_optimizer_steps':0}
    try:
        bridge=read_json(parent/'fidelity/bridge_expected.json')['models'];calibration=read_json(parent/'calibration_manifest.json')
        for kind in ('nvfp4','bf16'):
            name='kl_replay_'+kind;hit=False
            def callback(phase,**fields):
                nonlocal hit
                progress(name+':'+phase,**fields)
                if phase==kind+'_dev' and fields.get('completed')==0 and not hit:
                    hit=True;report['native_probes'][name]=native_probe(bridge[name],folder/name,name)
            report['variants'][name]=serve_variant(Path(info['exports'][kind]['path']),calibration['tokenizer'],
                                        root/'runs'/SOURCE,folder/name,kind,callback)
            assert hit;atomic_json(folder/'partial_report.json',report)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,gpu=gpu_snapshot())
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:done.set();thread.join(timeout=10)

if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
