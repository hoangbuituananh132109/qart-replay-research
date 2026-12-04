"""Full-vocabulary conditional-distribution comparisons on identical prefixes."""


def compare(ref_logp, student_logp, targets):
    import torch
    assert ref_logp.shape==student_logp.shape and ref_logp.ndim==2
    assert ref_logp.shape[0]==len(targets) and ref_logp.shape[1]>=20
    p,q=ref_logp.exp(),student_logp.exp()
    forward=(p*(ref_logp-student_logp)).sum(-1)
    reverse=(q*(student_logp-ref_logp)).sum(-1)
    assert min(float(forward.min()),float(reverse.min())) > -1e-4
    ref_ids=ref_logp.topk(20,dim=-1).indices
    ids=student_logp.topk(20,dim=-1).indices
    result={'kl_teacher_student_nats':forward.clamp_min(0),'kl_student_teacher_nats':reverse.clamp_min(0),
            'top1_agreement':(ref_ids[:,0]==ids[:,0]).float(),
            'teacher_token_nll':-student_logp.gather(1,targets[:,None]).squeeze(1),
            'reference_token_nll':-ref_logp.gather(1,targets[:,None]).squeeze(1)}
    for k in (5,20):
        overlap=(ids[:,:k,None]==ref_ids[:,None,:k]).any(-1).float().mean(-1)
        result[f'top{k}_overlap_fraction']=overlap
        result[f'teacher_top{k}_mass_student']=q.gather(1,ref_ids[:,:k]).sum(-1)
        result[f'teacher_top{k}_mass_reference']=p.gather(1,ref_ids[:,:k]).sum(-1)
    return result


def summary(values):
    import torch
    x=values.detach().float()
    assert x.ndim==1 and len(x)>0 and torch.isfinite(x).all()
    return {'n':len(x),'mean':float(x.mean()),'p50':float(x.median()),
            'p95':float(torch.quantile(x,.95)),'min':float(x.min()),'max':float(x.max())}
