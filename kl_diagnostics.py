"""Same frozen HF/QDQ metric and native probe fixtures as the prior pilot."""
import gc,json,sys
from pathlib import Path
from qart.core import read_json,atomic_json,append_jsonl,sha256
from fidelity_metrics import compare,summary
from recovery_diagnostics import load_model,collect,clean_export

def run(folder):
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.nn import TensorQuantizer
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    objective=read_json(folder/'objective.json');manifest=read_json(folder/'manifest.json')
    fixture=read_json(folder/'fidelity_fixture.json');dest=folder/'fidelity';dest.mkdir(exist_ok=False)
    meta=[{'prompt_id':r['prompt_id'],'completion_index':j,'prediction_position':p,'target_id':t}
        for r in fixture['rows'] for j,p,t in zip(r['completion_indices'],r['prediction_positions'],r['target_ids'])]
    targets=torch.tensor([r['target_id'] for r in meta],device='cuda')
    teacher=load_model(objective['teacher_checkpoint']);ref=collect(teacher,fixture)
    del teacher;gc.collect();torch.cuda.empty_cache()
    report={'status':'STARTED','scope':'Full-vocabulary HF/QDQ conditional KL at the same frozen256 positions; not native KL',
        'positions':len(meta),'fixture_sha256':sha256(folder/'fidelity_fixture.json'),'comparisons':{}}
    bridge={'fixture_sha256':report['fixture_sha256'],'models':{}}
    def measure(name,lp,anchor,reference):
        metrics=compare(reference,lp,targets);key=name+'__vs__'+anchor
        report['comparisons'][key]={k:summary(v) for k,v in metrics.items()}
        vectors={k:v.tolist() for k,v in metrics.items()}
        for i,m in enumerate(meta):append_jsonl(dest/'positions.jsonl',{'candidate':name,'reference':anchor,**m,**{k:v[i] for k,v in vectors.items()}})
    def bridge_rows(name,lp):
        rows=[]
        for i in range(8):
            k=i*8+4;m=meta[k];r=fixture['rows'][i];values,ids=lp[k].topk(20)
            rows.append({**m,'input_ids':r['input_ids'][:m['prediction_position']+1],
                         'hf_top20_ids':ids.tolist(),'hf_top20_logprobs':values.tolist()})
        bridge['models'][name]=rows;atomic_json(dest/'bridge_expected.json',bridge)
    for step in (0,25,50):
        path=folder/'checkpoints'/f'step_{step:04d}'/'modelopt_model.pt'
        model=load_model(manifest['initial_checkpoint'],path)
        qs=[m for m in model.modules() if isinstance(m,TensorQuantizer)];assert sum(q.is_enabled for q in qs)==392
        on=collect(model,fixture);measure(f'kl_replay_{step}_qdq_on',on,'rl_bf16_50',ref)
        mtq.disable_quantizer(model,'*');assert not any(q.is_enabled for q in qs)
        off=collect(model,fixture);measure(f'kl_replay_{step}_qdq_off',off,'rl_bf16_50',ref)
        measure(f'kl_replay_{step}_qdq_on',on,f'kl_replay_{step}_qdq_off',off)
        if step==50:
            bridge_rows('kl_replay_nvfp4',on);bridge_rows('kl_replay_bf16',off)
            report['clean_export']=clean_export(model,manifest['initial_checkpoint'],
                read_json(folder/'calibration_manifest.json')['tokenizer'],folder/'bf16_checkpoint')
        atomic_json(dest/'report.json',report);print('KL_FIDELITY_STEP_DONE',step,flush=True)
        del model,on,off;gc.collect();torch.cuda.empty_cache()
    report['status']='COMPLETE';atomic_json(dest/'report.json',report);print('KL_FIDELITY_COMPLETE',flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
