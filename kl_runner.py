"""Exact CPU gate and one monitored original-init SFT+KL execution."""
import json,math,os,subprocess,sys,threading,time,traceback
from pathlib import Path
from qart.core import read_json,atomic_json,put_immutable,sha256,append_jsonl
from quant_tools import SOURCE_RUN,gpu_snapshot,stop_process,serve_variant
from recovery_diagnostics import QART_RUN,native_probe
PREP='kl_replay_prepared_20261204_a01'
RECOVERY='qart-recovery-qat-s42-20261204-a01'
FILES=('replay_kl.py','kl_train.py','kl_runner.py','kl_diagnostics.py','kl_binding.py',
       'qat_train.py','qat_support.py','quant_tools.py','audit_sft_history.py','recovery_diagnostics.py','fidelity_metrics.py')
PACKAGES=('torch','transformers','vllm','nvidia-modelopt','math-verify')

def hashes():
    return {str(p):sha256(p) for p in [*(Path('/root')/n for n in FILES),*sorted(Path('/root/qart').glob('*.py')),
                                     Path('/root/tests/test_replay_kl.py')]}

def gate(root):
    import importlib.metadata as metadata
    import unittest
    import modelopt.torch.quantization as mtq
    from qart.sft_data import load_selected
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    request=CompletionRequest(model='qart',prompt=[9707,0],max_tokens=1,temperature=0,logprobs=20,
                              return_token_ids=True,return_tokens_as_token_ids=True)
    assert request.return_tokens_as_token_ids and request.return_token_ids
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('/root/tests',pattern='test_replay_kl.py'))
    assert result.wasSuccessful()
    old=root/'qat_runs'/QART_RUN;prior=read_json(old/'cpu_gate.json');recovery=root/'qat_runs'/RECOVERY
    packages={n:metadata.version(n) for n in PACKAGES};assert packages==prior['packages']
    unchanged=[*Path('/root/qart').glob('*.py'),*(Path('/root')/n for n in ('qat_train.py','qat_support.py','quant_tools.py','audit_sft_history.py'))]
    for p in unchanged:assert sha256(p)==prior['code_hashes'][str(p)],str(p)
    rgate=read_json(recovery/'cpu_gate.json')
    for n in ('recovery_diagnostics.py','fidelity_metrics.py'):assert sha256('/root/'+n)==rgate['code_hashes']['/root/'+n]
    assert sha256(old/'manifest.json')==prior['manifest_sha256']
    assert sha256(old/'calibration_manifest.json')==prior['calibration_manifest_sha256']
    manifest=read_json(old/'manifest.json');calib=read_json(old/'calibration_manifest.json')
    assert manifest['config']['shuffle'] is False and manifest['config']['epochs']==1
    batches=[load_selected(root/'runs'/SOURCE_RUN,b) for b in manifest['batches']]
    assert len(batches)==50 and sum(map(len,batches))==1845 and sum(b['tokens'] for b in manifest['batches'])==868424
    assert len(calib['calibration'])==128 and calib['calibration_tokens']==78591
    assert json.loads(json.dumps(mtq.NVFP4_DEFAULT_CFG))==read_json(old/'resolved_quant_config.json')
    teacher=root/'runs'/SOURCE_RUN/'checkpoints/step_0050';initial=Path(manifest['initial_checkpoint'])
    receipts={}
    for cp in (initial,teacher):
        receipt=read_json(cp/'COMPLETE.json')
        for n,info in receipt['files'].items():
            if n.endswith('.safetensors') or n=='config.json':assert sha256(cp/n)==info['sha256']
        receipts[str(cp)]=sha256(cp/'COMPLETE.json')
    assert sha256(initial/'COMPLETE.json')==manifest['initial_complete_sha256']
    for split in ('dev','math500'):assert sha256(root/'runs'/SOURCE_RUN/f'{split}.json')==calib['dataset_sha256'][split]
    fixture=recovery/'fidelity_fixture.json';assert sha256(fixture)==rgate['input_sha256']['fidelity_fixture.json']
    assert read_json(recovery/'fidelity/report.json')['status']=='COMPLETE'
    objective={'kind':'SFT_PLUS_FORWARD_KL','kl_coefficient':1.,'temperature':1.,'direction':'teacher||student',
        'teacher_checkpoint':str(teacher),'teacher_complete_sha256':sha256(teacher/'COMPLETE.json'),
        'student_init':str(initial),'denominator':'same global completion loss tokens per batch for CE and KL',
        'teacher_frozen':True,'kl_vocabulary':'full','prompt_loss':False,'native_kl_claim':False}
    target=root/PREP;target.mkdir(exist_ok=True)
    inputs={'manifest.json':manifest,'calibration_manifest.json':calib,'objective.json':objective,
        'fidelity_fixture.json':read_json(fixture),'baseline_receipts.json':{
            'sft_run':QART_RUN,'sft_report_sha256':sha256(old/'report.json'),
            'recovery_run':RECOVERY,'recovery_report_sha256':sha256(recovery/'report.json'),
            'sft_mean_heldout_kl':read_json(recovery/'fidelity/report.json')['comparisons']['qart_50_qdq_on__vs__rl_bf16_50']['kl_teacher_student_nats']['mean']}}
    for n,v in inputs.items():atomic_json(target/n,v)
    receipt={'status':'PASS','packages':packages,'code_hashes':hashes(),'checkpoint_receipts':receipts,
             'input_sha256':{n:sha256(target/n) for n in inputs},'objective_tests':result.testsRun,
             'records':1845,'tokens':868424,'steps':50,'fixture_positions':256}
    atomic_json(target/'gate.json',receipt);print('KL_CPU_GATE_PASS',json.dumps(receipt),flush=True)

def audit_kl(folder):
    import pyarrow.parquet as pq
    tokens=0;teacher_tokens=0
    for b in read_json(folder/'manifest.json')['batches']:
        step=b['source_step'];rows=pq.read_table(folder/'sft_steps'/f'{step:04d}.learner_pre_update.parquet').to_pylist()
        numerator=0.
        for r in rows:
            assert len(r['teacher_to_student_kl'])==len(r['teacher_target_logprobs'])==len(r['old_training_logprobs'])
            assert all(math.isfinite(x) and x<=1e-5 for x in r['teacher_target_logprobs'])
            assert all(math.isfinite(x) and x>-1e-4 for x in r['teacher_to_student_kl'])
            numerator+=math.fsum(v for v,m in zip(r['teacher_to_student_kl'],r['completion_loss_mask']) if m)
            tokens+=r['tokens']
        info=read_json(folder/'sft_steps'/f'{step:04d}.UPDATED.json')
        assert abs(numerator/b['tokens']-info['kl'])<1e-5
        assert abs(info['loss']-info['nll']-info['kl'])<1e-7
        assert info['teacher_gradients_absent'] and info['teacher_completion_tokens']==b['tokens']
        teacher_tokens+=info['teacher_scored_tokens']
    assert tokens==868424
    report={'status':'PASS','steps':50,'completion_loss_tokens':tokens,'teacher_forward_tokens':teacher_tokens,
            'checks':['per-token finite full-vocab KL','teacher target LP lengths','masked KL reconstructed','loss=NLL+KL','teacher gradients absent']}
    atomic_json(folder/'kl_history_audit.json',report);return report

def run(root,run_id):
    assert run_id and all(c.isalnum() or c in '-_' for c in run_id)
    gate_info=read_json(root/PREP/'gate.json');assert gate_info['status']=='PASS' and gate_info['code_hashes']==hashes()
    for n,digest in gate_info['input_sha256'].items():assert sha256(root/PREP/n)==digest
    folder=root/'qat_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    for n in (*gate_info['input_sha256'],'gate.json'):put_immutable(folder/('cpu_gate.json' if n=='gate.json' else n),read_json(root/PREP/n))
    start=time.monotonic();done=threading.Event();active=None;state={'status':'STARTED'}
    def progress(phase,**fields):
        if phase not in ('FAIL','COMPLETE') and time.monotonic()-start>3300:raise TimeoutError('KL global55min guard')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**fields);atomic_json(folder/'status.json',state)
    def monitor():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    probe=gpu_snapshot();assert 'B200' in probe['gpu_csv'];progress('initialize')
    put_immutable(folder/'attempt.json',{'run_id':run_id,'utc':time.time(),
        'modal_environment':{k:os.environ[k] for k in ('MODAL_TASK_ID','MODAL_IMAGE_ID','MODAL_FUNCTION_ID') if k in os.environ},**probe})
    for cmd,n in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/n).write_text(p.stdout+p.stderr)
    watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
    report={'status':'STARTED','run_id':run_id,'variants':{},'native_probes':{}}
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
            if active.returncode:raise RuntimeError(f'child failed {active.returncode}: {log_path.name}')
        finally:stop_process(active);thread.join(timeout=10);log.close();active=None
    try:
        progress('replay_sft_plus_kl_training');execute([sys.executable,'/root/kl_train.py',str(folder)],folder/'train.log',2700)
        report['train']=read_json(folder/'train_report.json');assert report['train']['status']=='TRAIN_COMPLETE'
        assert report['train']['teacher_parameters_unchanged'] and report['train']['teacher_gradients_absent']
        from audit_sft_history import audit
        report['history_validation']=audit(folder,root/'runs'/SOURCE_RUN);report['kl_validation']=audit_kl(folder)
        progress('heldout_fixed_prefix_diagnostics')
        execute([sys.executable,'/root/kl_diagnostics.py',str(folder)],folder/'fidelity.log',600)
        assert read_json(folder/'fidelity/report.json')['status']=='COMPLETE'
        bridge=read_json(folder/'fidelity/bridge_expected.json')['models'];calib=read_json(folder/'calibration_manifest.json')
        for name,model,kind in [('kl_replay_nvfp4',folder/'nvfp4_checkpoint','nvfp4'),('kl_replay_bf16',folder/'bf16_checkpoint','bf16')]:
            hit=False
            def callback(phase,**fields):
                nonlocal hit
                progress(name+':'+phase,**fields)
                if phase==kind+'_dev' and fields.get('completed')==0 and not hit:
                    hit=True;report['native_probes'][name]=native_probe(bridge[name],folder/name,name)
            report['variants'][name]=serve_variant(model,calib['tokenizer'],root/'runs'/SOURCE_RUN,folder/name,kind,callback)
            assert hit;atomic_json(folder/'partial_report.json',report)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,gpu=gpu_snapshot(),no_new_rollouts=True)
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:stop_process(active);done.set();watcher.join(timeout=10)

if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
