import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from replay_kl import token_terms,completion_terms,masked_objective

class ReplayKLTests(unittest.TestCase):
    def test_full_vocabulary_forward_kl_and_frozen_teacher(self):
        s=torch.tensor([[.2,-.3,1.1],[1.,.4,-.6]],requires_grad=True)
        t=torch.tensor([[1.,-.2,.1],[-.3,.8,1.]],requires_grad=True)
        targets=torch.tensor([2,1]);terms=token_terms(s,t,targets)
        p=t.detach().softmax(-1);expected=(p*(t.detach().log_softmax(-1)-s.log_softmax(-1))).sum(-1)
        torch.testing.assert_close(terms[1],expected)
        torch.testing.assert_close(terms[0],s.log_softmax(-1).gather(1,targets[:,None]).squeeze(1))
        loss=masked_objective(terms,torch.tensor([True,False]),7,1.)[0];loss.backward()
        self.assertIsNone(t.grad);self.assertGreater(float(s.grad[0].abs().sum()),0)
        self.assertEqual(float(s.grad[1].abs().sum()),0)
        self.assertFalse(torch.allclose(expected,(s.detach().softmax(-1)*(s.detach().log_softmax(-1)-t.detach().log_softmax(-1))).sum(-1)))

    def test_lambda_zero_matches_ce_and_global_denominator(self):
        torch.manual_seed(3);s=torch.randn(5,23,requires_grad=True);t=torch.randn(5,23)
        targets=torch.tensor([1,2,3,4,5]);mask=torch.tensor([True,False,True,True,False])
        terms=token_terms(s,t,targets);loss,nll,kl=masked_objective(terms,mask,19,0.)
        expected=(torch.nn.functional.cross_entropy(s,targets,reduction='none')*mask).sum()/19
        torch.testing.assert_close(loss,expected)
        actual=torch.autograd.grad(loss,s,retain_graph=True)[0]
        torch.testing.assert_close(actual,torch.autograd.grad(expected,s)[0])
        self.assertGreater(float(kl),0)

    def test_causal_alignment_and_chunked_student_gradient(self):
        torch.manual_seed(9)
        cfg=Qwen2Config(vocab_size=24,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=1,attention_dropout=0.)
        student=Qwen2ForCausalLM(cfg).eval();teacher=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        prompt=[3,4,5];completion=[6,7,2];ids=torch.tensor([prompt+completion])
        result=completion_terms(student,teacher,prompt,completion,chunk=2)
        with torch.no_grad():tl=teacher(ids,use_cache=False).logits[0,2:5]
        sl=student(ids,use_cache=False).logits[0,2:5]
        expected=token_terms(sl,tl,torch.tensor(completion))
        torch.testing.assert_close(result,expected,atol=2e-6,rtol=2e-6)
        mask=torch.ones(3,dtype=torch.bool)
        actual_loss=masked_objective(result,mask,3,1.)[0]
        expected_loss=masked_objective(expected,mask,3,1.)[0]
        weight=student.model.layers[0].self_attn.q_proj.weight
        g1=torch.autograd.grad(actual_loss,weight)[0];g2=torch.autograd.grad(expected_loss,weight)[0]
        torch.testing.assert_close(g1,g2,atol=2e-6,rtol=2e-6)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

if __name__=='__main__':unittest.main()
