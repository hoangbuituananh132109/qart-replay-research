import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from qart.policy import sample, completion_logprobs, grpo_loss, MasterAdam
from qart.policy import sft_loss


def tiny():
    torch.manual_seed(4)
    c = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=1, max_position_embeddings=64,
                    pad_token_id=0, eos_token_id=2, attention_dropout=0.)
    return Qwen2ForCausalLM(c).eval()


def test_sampled_logp_and_causal_alignment():
    m = tiny()
    rows = sample(m, [[3,4,5], [6,7]], 5, 0, [2], generator=torch.Generator().manual_seed(9))
    for prompt, row in zip([[3,4,5], [6,7]], rows):
        p = completion_logprobs(m, prompt, row['completion_token_ids'], chunk=2)
        torch.testing.assert_close(p.detach(), torch.tensor(row['behavior_logprobs']), atol=2e-6, rtol=2e-6)
        ids = torch.tensor([prompt + row['completion_token_ids']])
        logits = m(ids).logits[0, len(prompt)-1:-1]
        ref = logits.log_softmax(-1).gather(1, ids[0,len(prompt):,None]).squeeze(1)
        torch.testing.assert_close(p, ref)


def test_grpo_zero_signed_loss_nonzero_gradient_and_clipping():
    p = torch.zeros(4, requires_grad=True)
    a = torch.tensor([1.,1.,-1.,-1.])
    loss = grpo_loss(p, torch.zeros(4), a, 4, .2)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(p.grad, -a/4)
    q = torch.tensor([.5], requires_grad=True)
    grpo_loss(q, torch.zeros(1), 1., 1, .2).backward()
    assert q.grad.item() == 0


def test_microbatch_global_denominator_and_master_update():
    m = tiny()
    opt = MasterAdam(m, 1e-3)
    old = m.model.embed_tokens.weight.detach().clone()
    p = completion_logprobs(m, [3,4], [5,6], chunk=1)
    grpo_loss(p, p.detach(), 1., 2, .2).backward()
    info = opt.step(1e-3, 1.)
    assert info['grad_norm'] > 0
    assert info['master_update_norm'] > 0
    assert not torch.equal(old, m.model.embed_tokens.weight)
    assert all(x.dtype == torch.float32 for x in opt.master)


def test_eos_is_action_padding_is_not():
    m = tiny()
    # Force EOS with a constant output head, while preserving exact normalization.
    with torch.no_grad():
        m.lm_head.weight.zero_()
    rows = sample(m, [[3,4]], 10, 0, list(range(32)), greedy=True)
    assert len(rows[0]['completion_token_ids']) == 1
    assert rows[0]['finish_reason'] == 'eos'


def test_verifier():
    from qart.core import verify_answer
    assert verify_answer(r'answer: \boxed{\frac{1}{2}}', r'\boxed{0.5}')[0] == 1
    assert verify_answer(r'answer: \boxed{3}', r'\boxed{4}')[0] == 0


def test_finished_rows_removed_from_cache_and_compute():
    m = tiny()
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []
        def forward(self, x):
            self.batch_sizes.append(x.shape[0])
            logits = torch.zeros(x.shape[0],32)
            logits[:,2] = 10
            if len(self.batch_sizes) == 1:
                logits[1,2] = 0
                logits[1,3] = 10
            return logits
    head = Head()
    m.lm_head = head
    rows = sample(m,[[3,4],[5,6,7]],10,0,[2],greedy=True)
    assert head.batch_sizes == [2,1]
    assert rows[0]['completion_token_ids'] == [2]
    assert rows[1]['completion_token_ids'] == [3,2]
    assert len(rows[0]['behavior_logprobs']) == 1
    assert len(rows[1]['behavior_logprobs']) == 2


def test_sft_mask_and_global_microbatch_denominator():
    a=torch.tensor([-2.,-99.],requires_grad=True)
    b=torch.tensor([-3.],requires_grad=True)
    loss=sft_loss(a,torch.tensor([True,False]),2)+sft_loss(b,torch.tensor([True]),2)
    assert loss.item()==2.5
    loss.backward()
    torch.testing.assert_close(a.grad,torch.tensor([-.5,0.]))
    torch.testing.assert_close(b.grad,torch.tensor([-.5]))


def test_sft_completion_only_matches_direct_causal_cross_entropy():
    m=tiny()
    prompt,completion=[3,4],[5,6,2]
    lp=completion_logprobs(m,prompt,completion,chunk=2)
    actual=sft_loss(lp,torch.ones(3,dtype=torch.bool),3)
    ids=torch.tensor([prompt+completion])
    logits=m(ids).logits[0,len(prompt)-1:-1]
    expected=torch.nn.functional.cross_entropy(logits,torch.tensor(completion))
    torch.testing.assert_close(actual,expected)
