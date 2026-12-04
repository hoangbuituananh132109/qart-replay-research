"""Full-vocabulary final-teacher distillation on historical completion tokens."""
def token_terms(student_logits,teacher_logits,targets):
    import torch
    import torch.nn.functional as F
    assert student_logits.shape==teacher_logits.shape and student_logits.ndim==2
    assert targets.shape==(len(student_logits),)
    slp=F.log_softmax(student_logits.float(),dim=-1)
    tlp=F.log_softmax(teacher_logits.detach().float(),dim=-1)
    lp=slp.gather(1,targets[:,None]).squeeze(1)
    kl=(tlp.exp()*(tlp-slp)).sum(-1)
    teacher_lp=tlp.gather(1,targets[:,None]).squeeze(1)
    return torch.stack((lp,kl,teacher_lp))
def completion_terms(student,teacher,prompt,completion,chunk=128):
    import torch
    from torch.utils.checkpoint import checkpoint
    assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
    device=next(student.parameters()).device
    ids=torch.tensor([prompt+completion],dtype=torch.long,device=device)
    begin=len(prompt)-1;end=begin+len(completion)
    with torch.no_grad():
        th=teacher.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,begin:end]
    sh=student.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,begin:end]
    targets=ids[0,len(prompt):];out=[]
    for i in range(0,len(completion),chunk):
        def project(s,t,y):
            with torch.no_grad():teacher_logits=teacher.lm_head(t)
            return token_terms(student.lm_head(s),teacher_logits,y)
        args=(sh[i:i+chunk],th[i:i+chunk],targets[i:i+chunk])
        out.append(checkpoint(project,*args,use_reentrant=False) if torch.is_grad_enabled() else project(*args))
    return torch.cat(out,dim=1)
def masked_objective(terms,mask,denominator,coefficient=1.):
    assert terms.shape==(3,len(mask)) and denominator>0
    m=mask.to(device=terms.device,dtype=terms.dtype)
    nll=-(terms[0]*m).sum()/denominator
    kl=(terms[1]*m).sum()/denominator
    return nll+coefficient*kl,nll,kl
