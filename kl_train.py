"""Add forward KL without changing original QAT initialization or schedule."""
import hashlib,json,sys,time
from pathlib import Path
import torch
from qart.core import read_json,atomic_json,put_immutable,sha256
from qart.trainer import parquet_once
from replay_kl import completion_terms,masked_objective
import qat_train as base

def parameter_digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def train(folder):
    from transformers import AutoModelForCausalLM
    import modelopt.torch.opt as mto
    objective=read_json(folder/'objective.json');assert objective['kl_coefficient']==objective['temperature']==1.
    original={name:getattr(base,name) for name in ('freeze_calibration','completion_logprobs','sft_loss','update_sft')}
    holder={};last={};smoke={}
    def teacher(model):
        if 'teacher' not in holder:
            t=AutoModelForCausalLM.from_pretrained(objective['teacher_checkpoint'],local_files_only=True,
                        torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
            t.config.use_cache=False
            assert all(p.dtype==torch.bfloat16 for p in t.parameters())
            assert not any('quantizer' in n for n,_ in t.named_modules())
            assert not ({p.data_ptr() for p in t.parameters()} & {p.data_ptr() for p in model.parameters()})
            holder['teacher']=t;holder['parameter_digest_before']=parameter_digest(t)
            atomic_json(folder/'teacher_initial.json',{'checkpoint':objective['teacher_checkpoint'],
                'complete_sha256':objective['teacher_complete_sha256'],'frozen':True,'eval':True,
                'parameter_digest':holder['parameter_digest_before']})
            print('KL_TEACHER_READY',json.dumps({'checkpoint':objective['teacher_checkpoint'],'frozen':True}),flush=True)
        return holder['teacher']
    def frozen_and_snapshot(model):
        inventory=original['freeze_calibration'](model)
        dest=folder/'checkpoints/step_0000';dest.mkdir(parents=True,exist_ok=False)
        mto.save(model,dest/'modelopt_model.pt');p=dest/'modelopt_model.pt'
        put_immutable(dest/'COMPLETE.json',{'step':0,'no_optimizer_update':True,
            'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}}})
        return inventory
    def smoke_completion(model,prompt,completion,chunk=128,**kwargs):
        terms=completion_terms(model,teacher(model),prompt,completion,chunk)
        last['terms']=terms
        if not smoke:
            mask=torch.ones(len(completion),device=terms.device,dtype=torch.bool)
            _,ce,kl=masked_objective(terms,mask,len(completion),1.)
            p=dict(model.named_parameters())['model.layers.0.self_attn.q_proj.weight']
            g_ce=torch.autograd.grad(ce,p,retain_graph=True)[0].float()
            g_kl=torch.autograd.grad(kl,p,retain_graph=True)[0].float()
            a=float(g_ce.norm());b=float(g_kl.norm());assert min(a,b)>0 and torch.isfinite(g_kl).all()
            smoke.update(ce=float(ce.detach()),kl=float(kl.detach()),kl_coefficient=1.,temperature=1.,
                probe_parameter='model.layers.0.self_attn.q_proj.weight',probe_tokens=len(completion),
                ce_gradient_norm=a,kl_gradient_norm=b,gradient_norm_ratio=b/a,
                gradient_cosine=float((g_ce*g_kl).sum()/(g_ce.norm()*g_kl.norm())),
                teacher_gradients_absent=all(p.grad is None for p in holder['teacher'].parameters()))
            atomic_json(folder/'kl_smoke_terms.json',smoke);print('KL_BRANCH_SMOKE',json.dumps(smoke),flush=True)
        return terms[0]
    def smoke_loss(lp,mask,total):
        assert lp.data_ptr()==last['terms'][0].data_ptr()
        return masked_objective(last['terms'],mask,total,1.)[0]
    def update(model,optimizer,rows,cfg,path,step,monitor,commit,lr):
        optimizer.zero_grad();start=time.monotonic();total=sum(sum(r['completion_loss_mask']) for r in rows)
        t=teacher(model);assert not t.training and all(not p.requires_grad and p.grad is None for p in t.parameters())
        trainable={id(p) for group in optimizer.opt.param_groups for p in group['params']}
        assert not trainable & {id(p) for p in t.parameters()}
        model.train();records=[];total_ce=0.;total_kl=0.;teacher_s=0.
        for i,row in enumerate(rows):
            monitor.update('sft_kl_update',step=step,microbatch=i,total_microbatches=len(rows))
            terms=completion_terms(model,t,row['prompt_token_ids'],row['completion_token_ids'],cfg['logit_chunk_size'])
            mask=torch.tensor(row['completion_loss_mask'],device=terms.device,dtype=torch.bool)
            loss,ce,kl=masked_objective(terms,mask,total,1.)
            assert torch.isfinite(terms).all() and torch.isfinite(loss) and float(terms[1].detach().min())>-1e-4
            records.append({'source_step':row['source_step'],'group_id':row['group_id'],'sample_id':row['sample_id'],
                'prompt_id':row['prompt_id'],'finish_reason':row['finish_reason'],'origin':'sft_learner_pre_update',
                'old_training_logprobs':terms[0].detach().cpu().tolist(),
                'teacher_target_logprobs':terms[2].detach().cpu().tolist(),
                'teacher_to_student_kl':terms[1].detach().cpu().tolist(),
                'completion_loss_mask':row['completion_loss_mask'],'tokens':int(mask.sum()),
                'nll':float(-(terms[0].detach()*mask).sum()/mask.sum())})
            total_ce+=float(ce.detach());total_kl+=float(kl.detach());loss.backward()
            del terms,mask,loss,ce,kl
        parquet_once(path/'sft_steps'/f'{step:04d}.learner_pre_update.parquet',records)
        from qart.sft_data import identities
        put_immutable(path/'sft_steps'/f'{step:04d}.PENDING.json',
                      {'step':step,'records':len(rows),'tokens':total,'selected_ids':identities(rows)})
        commit();backward_io_s=time.monotonic()-start
        info=optimizer.step(lr,cfg['max_grad_norm'])
        assert all(p.grad is None for p in t.parameters())
        info.update(step=step,nll=total_ce,kl=total_kl,loss=total_ce+total_kl,kl_coefficient=1.,temperature=1.,
            records=len(rows),tokens=total,teacher_completion_tokens=total,
            teacher_scored_tokens=sum(len(r['prompt_token_ids'])+len(r['completion_token_ids']) for r in rows),
            correct_cap_hit=sum(r['finish_reason']=='length' for r in rows),
            from_all_correct_groups=sum(r.get('group_reward_mean')==1 for r in rows),
            backward_io_s=backward_io_s,update_total_s=time.monotonic()-start,lr=lr,teacher_gradients_absent=True)
        model.eval();return info
    base.freeze_calibration=frozen_and_snapshot;base.completion_logprobs=smoke_completion
    base.sft_loss=smoke_loss;base.update_sft=update
    try:
        base.train(folder)
        after=parameter_digest(holder['teacher']);assert after==holder['parameter_digest_before']
        result=read_json(folder/'train_report.json')
        result.update(kind='NVFP4_REPLAY_SFT_PLUS_FINAL_BF16_KL',objective=objective,
                      teacher_parameter_digest_before=holder['parameter_digest_before'],teacher_parameter_digest_after=after,
                      teacher_parameters_unchanged=True,teacher_gradients_absent=all(p.grad is None for p in holder['teacher'].parameters()))
        atomic_json(folder/'train_report.json',result)
        print('KL_TRAIN_COMPLETE',json.dumps({k:result[k] for k in ('status','optimizer_steps','consumed_records','completion_tokens','teacher_parameters_unchanged')}),flush=True)
    finally:
        for name,value in original.items():setattr(base,name,value)

if __name__=='__main__':train(Path(sys.argv[1]))
