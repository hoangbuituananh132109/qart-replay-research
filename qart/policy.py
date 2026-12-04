import time
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@torch.inference_mode()
def sample(model, prompts, max_new, pad_id, eos_ids, temperature=1., greedy=False, generator=None, progress=None):
    device = next(model.parameters()).device
    batch = len(prompts)
    width = max(map(len, prompts))
    ids = torch.full((batch, width), pad_id, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, -len(p):] = torch.tensor(p, device=device)
        mask[i, -len(p):] = 1
    positions = mask.cumsum(-1)-1
    positions.masked_fill_(mask == 0, 0)
    row_map = torch.arange(batch, device=device)
    lengths = torch.zeros(batch, device=device, dtype=torch.long)
    out_ids = torch.full((batch, max_new), pad_id, device=device, dtype=torch.long)
    out_lp = torch.zeros((batch, max_new), device=device, dtype=torch.float32)
    past = None
    model.eval()
    for t in range(max_new):
        out = model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                          past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()/temperature
        lp = F.log_softmax(logits, dim=-1)
        token = logits.argmax(-1) if greedy else torch.multinomial(lp.exp(), 1, generator=generator).squeeze(-1)
        out_ids[row_map, t] = token
        out_lp[row_map, t] = lp.gather(1, token[:, None]).squeeze(1)
        lengths[row_map] += 1
        stop = torch.zeros_like(token, dtype=torch.bool)
        for eos in eos_ids:
            stop |= token == eos
        active = ~stop
        if progress is not None and (t == 0 or (t+1) % 128 == 0):
            progress(t+1, int(active.sum().item()))
        if not active.any().item():
            break
        keep = active.nonzero(as_tuple=False).squeeze(1)
        ids = token[keep, None]
        positions = mask.sum(-1, keepdim=True)[keep]
        if len(keep) != len(row_map):
            # Upstream DynamicCache operation: remove finished rows rather than
            # repeatedly computing every layer for EOS/padding until the tail ends.
            past.batch_select_indices(keep)
            mask = mask[keep]
            row_map = row_map[keep]
        mask = torch.cat((mask, torch.ones((len(keep),1),device=device,dtype=mask.dtype)), dim=-1)
    all_ids, all_lp, lens = out_ids.cpu(), out_lp.cpu(), lengths.cpu().tolist()
    rows = []
    eos_set = set(eos_ids)
    for i, n in enumerate(lens):
        tok = all_ids[i, :n].tolist()
        rows.append({'completion_token_ids': tok,
                     'behavior_logprobs': all_lp[i, :n].tolist(),
                     'completion_loss_mask': [True]*n,
                     'finish_reason': 'eos' if tok[-1] in eos_set else 'length'})
    return rows


def completion_logprobs(model, prompt, completion, chunk=128, grad=True):
    device = next(model.parameters()).device
    ids = torch.tensor([prompt+completion], device=device, dtype=torch.long)
    h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    # Hidden state P-1 predicts completion[0]; EOS is included, padding absent.
    h = h[0, len(prompt)-1:len(prompt)+len(completion)-1]
    target = ids[0, len(prompt):]
    result = []
    for i in range(0, len(completion), chunk):
        def project(x, y):
            return -F.cross_entropy(model.lm_head(x).float(), y, reduction='none')
        if grad and torch.is_grad_enabled():
            result.append(checkpoint(project, h[i:i+chunk], target[i:i+chunk], use_reentrant=False))
        else:
            result.append(project(h[i:i+chunk], target[i:i+chunk]))
    return torch.cat(result)


def grpo_loss(new_lp, old_lp, advantage, total_active_tokens, clip_epsilon):
    ratio = torch.exp(new_lp-old_lp)
    clipped = ratio.clamp(1-clip_epsilon, 1+clip_epsilon)
    return -torch.minimum(ratio*advantage, clipped*advantage).sum()/total_active_tokens


def sft_loss(current_lp, completion_mask, total_batch_tokens):
    if total_batch_tokens <= 0 or current_lp.shape != completion_mask.shape:
        raise ValueError('invalid SFT mask/denominator')
    return -(current_lp*completion_mask.to(current_lp.dtype)).sum()/total_batch_tokens


class MasterAdam:
    """BF16 forward/backward with explicit FP32 master weights and Adam state."""
    def __init__(self, model, lr, betas=(.9,.999), eps=1e-8):
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.master = [torch.nn.Parameter(p.detach().float().clone()) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, eps=eps, weight_decay=0., foreach=False)

    def zero_grad(self):
        for p in self.params:
            p.grad = None
        self.opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr, max_norm):
        for p, master in zip(self.params, self.master):
            master.grad = None if p.grad is None else p.grad.float()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.master, max_norm))
        if not torch.isfinite(torch.tensor(grad_norm)):
            raise RuntimeError('nonfinite gradient')
        for group in self.opt.param_groups:
            group['lr'] = lr
        self.opt.step()
        delta = torch.zeros((), device=self.master[0].device, dtype=torch.float32)
        for group in self.opt.param_groups:
            beta1, beta2 = group['betas']
            for master in group['params']:
                state = self.opt.state[master]
                if not state:
                    continue
                t = float(state['step'])
                update = (group['lr']/(1-beta1**t))*state['exp_avg']/(state['exp_avg_sq'].sqrt()/((1-beta2**t)**.5)+group['eps'])
                delta += update.square().sum()
        changed = 0
        for p, master in zip(self.params, self.master):
            changed += int(torch.count_nonzero(p != master.to(p.dtype)).item())
            p.copy_(master)
        self.zero_grad()
        return {'grad_norm': grad_norm, 'master_update_norm': float(delta.sqrt()), 'bf16_elements_changed': changed}

    def state_dict(self):
        return {'master': [p.detach().cpu() for p in self.master], 'optimizer': self.opt.state_dict()}
