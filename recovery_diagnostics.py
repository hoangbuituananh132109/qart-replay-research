"""Fixed-prefix distribution diagnostics; never a training loss."""
import gc,json,sys
from pathlib import Path
from qart.core import read_json,atomic_json,append_jsonl,sha256,put_immutable
from fidelity_metrics import compare,summary
QART_RUN='qart-sft-nvfp4-s42-20261204-a01'
MATCHED_RUN='qart-matched-bf16-qat-off-s42-20261204-a01'

def load_model(path,modelopt_path=None):
    import torch
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    if modelopt_path:
        import modelopt.torch.opt as mto
        m=mto.restore(m,modelopt_path)
    m.config.use_cache=False
    return m.cuda().eval()

def collect(model,fixture):
    import torch
    out=[]
    with torch.inference_mode():
        for r in fixture['rows']:
            h=model.model(input_ids=torch.tensor([r['input_ids']],device='cuda'),use_cache=False).last_hidden_state[0]
            out.append(model.lm_head(h[r['prediction_positions']]).float().log_softmax(-1))
    out=torch.cat(out);assert torch.isfinite(out).all()
    return out

def clean_export(restored,initial,tokenizer,dest):
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
    cfg=AutoConfig.from_pretrained(initial,local_files_only=True);assert not getattr(cfg,'quantization_config',None)
    clean=AutoModelForCausalLM.from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    state=restored.state_dict();clean.load_state_dict({n:state[n].detach().cpu() for n in clean.state_dict()},strict=True)
    rp=dict(restored.named_parameters())
    for n,p in clean.named_parameters():assert p.dtype==torch.bfloat16 and torch.equal(p,rp[n].detach().cpu()),n
    clean=clean.cuda();ids=torch.tensor([[9707,0,198,785,220,17,10,17,28,19]],device='cuda')
    with torch.inference_mode():
        a=restored(input_ids=ids,use_cache=False).logits;b=clean(input_ids=ids,use_cache=False).logits
    delta=float((a.float()-b.float()).abs().max());assert torch.equal(a,b),delta
    dest.mkdir(exist_ok=False);clean.cpu().save_pretrained(dest,safe_serialization=True,max_shard_size='2GB')
    AutoTokenizer.from_pretrained(tokenizer,local_files_only=True).save_pretrained(dest)
    result={'status':'PASS','parameter_equality':'bitwise','gpu_smoke_logit_error':delta,'not_dequantized_packed_weights':True,
            'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in dest.iterdir() if p.is_file()}}
    put_immutable(dest/'COMPLETE.json',result)
    del clean,state,a,b;gc.collect();torch.cuda.empty_cache()
    return result

def run(folder):
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.quantization.nn import TensorQuantizer
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    root=folder.parent.parent;manifest=read_json(folder/'manifest.json');fixture=read_json(folder/'fidelity_fixture.json')
    initial=root/'runs'/manifest['source_run']/'checkpoints/step_0000';dest=folder/'fidelity';dest.mkdir(exist_ok=False)
    positions=[{'prompt_id':r['prompt_id'],'completion_index':j,'prediction_position':p,'target_id':t}
        for r in fixture['rows'] for j,p,t in zip(r['completion_indices'],r['prediction_positions'],r['target_ids'])]
    targets=torch.tensor([r['target_id'] for r in positions],device='cuda');anchors={}
    report={'status':'STARTED','scope':'HF SDPA full-vocabulary conditional KL at frozen native-teacher prefixes',
        'fixture_sha256':sha256(folder/'fidelity_fixture.json'),'positions':len(positions),'models':{},'comparisons':{}}
    bridge={'fixture_sha256':report['fixture_sha256'],'models':{}}
    def compare_to(name,lp,anchor,ref):
        metrics=compare(ref,lp,targets);report['comparisons'][name+'__vs__'+anchor]={k:summary(v) for k,v in metrics.items()}
        vectors={k:v.tolist() for k,v in metrics.items()}
        for i,meta in enumerate(positions):append_jsonl(dest/'positions.jsonl',{'candidate':name,'reference':anchor,
            **meta,**{k:v[i] for k,v in vectors.items()}})
    def record(name,lp,path,bridge_name=None):
        report['models'][name]={'origin':str(path),'prediction_positions':len(lp)}
        for anchor,ref in anchors.items():compare_to(name,lp,anchor,ref)
        if bridge_name:
            rows=[]
            for i in range(8):
                k=i*8+4;meta=positions[k];r=fixture['rows'][i];values,ids=lp[k].topk(20)
                rows.append({**meta,'input_ids':r['input_ids'][:meta['prediction_position']+1],
                    'hf_top20_ids':ids.tolist(),'hf_top20_logprobs':values.tolist()})
            bridge['models'][bridge_name]=rows;atomic_json(dest/'bridge_expected.json',bridge)
        atomic_json(dest/'report.json',report);print('FIDELITY_MODEL_DONE',name,flush=True)
    for step in (0,25,50):
        name=f'rl_bf16_{step}';path=initial.parent/f'step_{step:04d}';model=load_model(path)
        lp=collect(model,fixture);anchors[name]=lp;record(name,lp,path,'teacher_bf16' if step==50 else None)
        del model;gc.collect();torch.cuda.empty_cache()
    for kind,base,steps in [('qart',root/'qat_runs'/QART_RUN,(25,50)),('recovery',folder,(0,25,50))]:
        for step in steps:
            path=base/'checkpoints'/f'step_{step:04d}'/'modelopt_model.pt';model=load_model(initial,path)
            qs=[q for q in model.modules() if isinstance(q,TensorQuantizer)];assert sum(q.is_enabled for q in qs)==392
            on=collect(model,fixture);record(f'{kind}_{step}_qdq_on',on,path,f'{kind}_nvfp4' if step==50 else None)
            mtq.disable_quantizer(model,'*');assert not any(q.is_enabled for q in qs)
            off=collect(model,fixture);record(f'{kind}_{step}_qdq_off',off,path,'recovery_bf16' if kind=='recovery' and step==50 else None)
            compare_to(f'{kind}_{step}_qdq_on',on,f'{kind}_{step}_qdq_off',off)
            if kind=='recovery' and step==50:
                report['clean_export']=clean_export(model,initial,read_json(folder/'calibration_manifest.json')['tokenizer'],folder/'bf16_checkpoint')
            del model,on,off;gc.collect();torch.cuda.empty_cache()
    for step in (25,50):
        path=root/'qat_runs'/MATCHED_RUN/'checkpoints'/f'step_{step:04d}';model=load_model(path)
        lp=collect(model,fixture);record(f'matched_bf16_sft_{step}',lp,path)
        del model,lp;gc.collect();torch.cuda.empty_cache()
    report.update(status='COMPLETE',note='256 conditional positions; not global policy KL or free-running equivalence.')
    atomic_json(dest/'report.json',report);print('FIDELITY_COMPLETE',len(report['comparisons']),flush=True)

def native_probe(records,folder,label):
    import urllib.request
    results=[]
    for i,r in enumerate(records):
        payload={'model':'qart','prompt':r['input_ids'],'max_tokens':1,'temperature':0,'seed':42,'logprobs':20,
                 'return_token_ids':True,'return_tokens_as_token_ids':True}
        req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:raw=json.loads(response.read())
        choice=raw['choices'][0];top=choice['logprobs']['top_logprobs'][0]
        parsed={int(k.removeprefix('token_id:')):v for k,v in top.items()};assert len(parsed)>=20
        expected=dict(zip(r['hf_top20_ids'],r['hf_top20_logprobs']));shared=set(expected)&set(parsed);assert shared
        record={'prompt_id':r['prompt_id'],'prediction_position':r['prediction_position'],'native_token_ids':choice.get('token_ids'),
            'top1_agreement':max(parsed,key=parsed.get)==r['hf_top20_ids'][0],'shared_top20':len(shared),
            'shared_logprob_mae':sum(abs(parsed[k]-expected[k]) for k in shared)/len(shared),'raw':raw}
        append_jsonl(folder/'native_prefix_probe.raw.jsonl',record);results.append(record)
    result={'status':'PASS','label':label,'n':len(results),
            **{k:sum(r[k] for r in results)/len(results) for k in ('top1_agreement','shared_top20','shared_logprob_mae')},
            'scope':'Native top20 vs HF at identical prefixes; not full native KL'}
    atomic_json(folder/'native_prefix_probe.json',result);print('NATIVE_PREFIX_PROBE',json.dumps(result),flush=True)
    return result

if __name__=='__main__':run(Path(sys.argv[1]))
