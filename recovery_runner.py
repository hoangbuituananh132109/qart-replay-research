"""CPU gate and bounded same-history recovery QAT orchestration."""
import json,os,subprocess,sys,threading,time,traceback
from pathlib import Path
from qart.core import read_json,atomic_json,put_immutable,sha256,append_jsonl
from quant_tools import SOURCE_RUN,gpu_snapshot,stop_process,serve_variant
from recovery_diagnostics import QART_RUN,MATCHED_RUN,native_probe
PREP='recovery_prepared_20261204_a01'
PACKAGES=('torch','transformers','vllm','nvidia-modelopt','math-verify')
FILES=('recovery_runner.py','recovery_train.py','recovery_diagnostics.py','fidelity_metrics.py','recovery_binding.py',
       'qat_train.py','qat_support.py','quant_tools.py','audit_sft_history.py')

def hashes():
    return {str(p):sha256(p) for p in [*(Path('/root')/f for f in FILES),*sorted(Path('/root/qart').glob('*.py')),
                                     Path('/root/tests/test_fidelity_metrics.py')]}

def gate(root):
    import importlib.metadata as metadata
    import random,runpy,unittest
    import pyarrow.parquet as pq
    from qart.sft_data import load_selected
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    api=CompletionRequest(model='qart',prompt=[9707,0],max_tokens=1,temperature=0,logprobs=20,
                          return_token_ids=True,return_tokens_as_token_ids=True)
    assert api.return_tokens_as_token_ids and api.return_token_ids
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('/root/tests',pattern='test_fidelity_metrics.py'))
    assert result.wasSuccessful()
    tests=runpy.run_path('/root/tests/test_torch.py')
    for n in ('test_sft_mask_and_global_microbatch_denominator','test_sft_completion_only_matches_direct_causal_cross_entropy'):
        tests[n]();print('CPU_OBJECTIVE_PASS',n,flush=True)
    old=root/'qat_runs'/QART_RUN;prior=read_json(old/'cpu_gate.json')
    packages={n:metadata.version(n) for n in PACKAGES};assert packages==prior['packages']
    unchanged=[*Path('/root/qart').glob('*.py'),*(Path('/root')/n for n in ('qat_train.py','qat_support.py','quant_tools.py','audit_sft_history.py'))]
    for p in unchanged:assert sha256(p)==prior['code_hashes'][str(p)],str(p)
    assert sha256(old/'manifest.json')==prior['manifest_sha256']
    assert sha256(old/'calibration_manifest.json')==prior['calibration_manifest_sha256']
    manifest=read_json(old/'manifest.json');calib=read_json(old/'calibration_manifest.json')
    assert manifest['config']['shuffle'] is False and manifest['config']['epochs']==1
    batches=[load_selected(root/'runs'/SOURCE_RUN,b) for b in manifest['batches']]
    assert len(batches)==50 and sum(map(len,batches))==1845 and sum(b['tokens'] for b in manifest['batches'])==868424
    assert len(calib['calibration'])==128 and calib['calibration_tokens']==78591
    source=root/'runs'/SOURCE_RUN;receipts={}
    checkpoints=[source/'checkpoints'/f'step_{s:04d}' for s in (0,25,50)]
    checkpoints += [root/'qat_runs'/run/'checkpoints'/f'step_{s:04d}' for run in (QART_RUN,MATCHED_RUN) for s in (25,50)]
    for cp in checkpoints:
        complete=read_json(cp/'COMPLETE.json')
        for name,info in complete['files'].items():
            if name.endswith('.safetensors') or name in ('config.json','modelopt_model.pt'):assert sha256(cp/name)==info['sha256'],str(cp/name)
        receipts[str(cp)]=sha256(cp/'COMPLETE.json')
    manifest.update(initial_checkpoint=str(source/'checkpoints/step_0050'),
                    initial_complete_sha256=sha256(source/'checkpoints/step_0050/COMPLETE.json'),
                    parent_manifest_sha256=sha256(old/'manifest.json'),
                    control_note='Final RL BF16 init, normal same-data calibration, fresh optimizer; same history/order/loss/50 updates.')
    for split in ('dev','math500'):assert sha256(source/f'{split}.json')==calib['dataset_sha256'][split]
    native=root/'quant_runs/qart-grpo-ptq-nvfp4-s42-20261204-a01/grpo_bf16/dev.parquet'
    assert sha256(native)==read_json(native.with_suffix('.sha256.json'))['sha256']
    rows=pq.read_table(native).to_pylist();assert len(rows)==256
    chosen=[];dev={r['prompt_id']:r for r in read_json(source/'dev.json')}
    for i in random.Random(1729).sample(range(len(rows)),32):
        r=rows[i];p=r['prompt_token_ids'];c=r['completion_token_ids'];assert len(c)>=8 and p==dev[r['prompt_id']]['prompt_token_ids']
        indices=[round(j*(len(c)-1)/7) for j in range(8)];assert len(set(indices))==8
        chosen.append({'source_row':i,'prompt_id':r['prompt_id'],'input_ids':p+c,'completion_indices':indices,
                       'prediction_positions':[len(p)-1+j for j in indices],'target_ids':[c[j] for j in indices],
                       'teacher_finish_reason':r['finish_reason']})
    fixture={'selection':'Uniform32 Dev rows, seed1729, no reward filtering;8 evenly spaced generated token positions',
             'source_parquet':str(native),'source_parquet_sha256':sha256(native),'rows':chosen}
    target=root/PREP;target.mkdir(exist_ok=True)
    for name,v in [('manifest.json',manifest),('calibration_manifest.json',calib),('fidelity_fixture.json',fixture)]:atomic_json(target/name,v)
    receipt={'status':'PASS','packages':packages,'code_hashes':hashes(),'source_receipts':receipts,
        'input_sha256':{n:sha256(target/n) for n in ('manifest.json','calibration_manifest.json','fidelity_fixture.json')},
        'records':1845,'tokens':868424,'steps':50,'fixture_prompts':32,'fixture_positions':256,
        'api_binding':{'module':CompletionRequest.__module__,'request':api.model_dump(exclude_none=True)},'metric_tests':result.testsRun}
    atomic_json(target/'gate.json',receipt);print('RECOVERY_CPU_GATE_PASS',json.dumps({k:v for k,v in receipt.items() if k not in ('api_binding','source_receipts')}),flush=True)

def run(root,run_id):
    assert run_id and all(c.isalnum() or c in '-_' for c in run_id)
    gate_info=read_json(root/PREP/'gate.json');assert gate_info['status']=='PASS' and gate_info['code_hashes']==hashes()
    for n,digest in gate_info['input_sha256'].items():assert sha256(root/PREP/n)==digest
    folder=root/'qat_runs'/run_id;folder.mkdir(parents=True,exist_ok=False)
    for n in (*gate_info['input_sha256'],'gate.json'):put_immutable(folder/('cpu_gate.json' if n=='gate.json' else n),read_json(root/PREP/n))
    start=time.monotonic();done=threading.Event();active=None;state={'status':'STARTED'}
    def progress(phase,**fields):
        if phase not in ('FAIL','COMPLETE') and time.monotonic()-start>3300:raise TimeoutError('recovery global guard')
        state.update(phase=phase,wall_s=time.monotonic()-start,utc=time.time(),**fields);atomic_json(folder/'status.json',state)
    def resources():
        while not done.wait(10):append_jsonl(folder/'resources.jsonl',gpu_snapshot())
    probe=gpu_snapshot();assert 'B200' in probe['gpu_csv'];progress('initialize')
    put_immutable(folder/'attempt.json',{'run_id':run_id,'utc':time.time(),'task_id':os.getenv('MODAL_TASK_ID'),**probe})
    for cmd,n in [(['nvidia-smi','-q'],'nvidia-smi.txt'),(['nvidia-smi','topo','-m'],'gpu-topology.txt')]:
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=15);(folder/n).write_text(p.stdout+p.stderr)
    watcher=threading.Thread(target=resources,daemon=True);watcher.start()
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
            if active.returncode:raise RuntimeError(f'child failed {active.returncode}; {log_path.name}')
        finally:stop_process(active);thread.join(timeout=10);log.close();active=None
    try:
        progress('recovery_qat_training');execute([sys.executable,'/root/recovery_train.py',str(folder)],folder/'train.log',2400)
        report['train']=read_json(folder/'train_report.json');assert report['train']['status']=='TRAIN_COMPLETE'
        from audit_sft_history import audit
        report['history_validation']=audit(folder,root/'runs'/SOURCE_RUN)
        progress('fixed_prefix_full_vocab_diagnostics')
        execute([sys.executable,'/root/recovery_diagnostics.py',str(folder)],folder/'fidelity.log',900)
        assert read_json(folder/'fidelity/report.json')['status']=='COMPLETE';report['fidelity_summary']='fidelity/report.json'
        bridge=read_json(folder/'fidelity/bridge_expected.json')['models'];calib=read_json(folder/'calibration_manifest.json')
        class ProbeComplete(Exception):pass
        for name,model,kind,full in [
            ('recovery_nvfp4',folder/'nvfp4_checkpoint','nvfp4',True),('recovery_bf16',folder/'bf16_checkpoint','bf16',True),
            ('qart_nvfp4',root/'qat_runs'/QART_RUN/'nvfp4_checkpoint','nvfp4',False),
            ('teacher_bf16',Path(read_json(folder/'manifest.json')['initial_checkpoint']),'bf16',False)]:
            hit=False
            def callback(phase,**fields):
                nonlocal hit
                progress(name+':'+phase,**fields)
                if phase==kind+'_dev' and fields.get('completed')==0 and not hit:
                    hit=True;report['native_probes'][name]=native_probe(bridge[name],folder/name,name)
                    atomic_json(folder/'partial_report.json',report)
                    if not full:raise ProbeComplete()
            try:
                result=serve_variant(model,calib['tokenizer'],root/'runs'/SOURCE_RUN,folder/name,kind,callback)
                assert full;report['variants'][name]=result
            except ProbeComplete:
                assert not full;report['variants'][name]={'status':'PROBE_COMPLETE','full_benchmark_reused':True}
            assert hit;atomic_json(folder/'partial_report.json',report)
        report.update(status='COMPLETE',wall_s=time.monotonic()-start,gpu=gpu_snapshot(),no_additional_pg_or_kl_training=True)
        atomic_json(folder/'report.json',report);progress('COMPLETE',status='COMPLETE')
    except BaseException as exc:
        report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc(),wall_s=time.monotonic()-start)
        atomic_json(folder/'failure.json',report);progress('FAIL',status='FAIL',error=repr(exc));raise
    finally:stop_process(active);done.set();watcher.join(timeout=10)

if __name__=='__main__':
    if sys.argv[1]=='gate':gate(Path(sys.argv[2]))
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError(sys.argv[1])
