"""Independent CPU audit. Does not train or modify an experiment checkpoint."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from replay_kl import token_terms, completion_terms, masked_objective


def tiny(dtype=torch.float32):
    cfg = Qwen2Config(vocab_size=31, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, attention_dropout=0.,
                      tie_word_embeddings=False)
    cfg._attn_implementation = 'sdpa'
    return Qwen2ForCausalLM(cfg).to(dtype).eval()


ROWS = [([3, 4, 5], [6, 7, 8, 2], [True, False, True, True]),
        ([9, 10], [11, 12, 2], [True, True, False]),
        ([13], [14, 2], [True, True])]


def direct_objective(student, teacher, rows, coefficient=1.):
    denominator = sum(sum(mask) for _, _, mask in rows)
    total = torch.zeros((), dtype=torch.float32)
    for prompt, completion, mask in rows:
        ids = torch.tensor([prompt + completion])
        with torch.no_grad():
            p = teacher(ids, use_cache=False).logits[0, len(prompt)-1:-1].float().softmax(-1)
        logits = student(ids, use_cache=False).logits[0, len(prompt)-1:-1].float()
        ce = F.cross_entropy(logits, torch.tensor(completion), reduction='none')
        # Independent PyTorch KL primitive: input log Q, target P => KL(P || Q).
        kl = F.kl_div(logits.log_softmax(-1), p, reduction='none').sum(-1)
        total = total + ((ce + coefficient * kl) * torch.tensor(mask)).sum() / denominator
    return total


class GradientAudit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(73)

    def test_analytic_logit_gradient_masks_and_coefficient(self):
        for coefficient in (0., .3, 1., 4.):
            logits = torch.randn(5, 13, requires_grad=True)
            teacher = torch.randn(5, 13, requires_grad=True)
            targets = torch.tensor([0, 3, 8, 1, 12])
            mask = torch.tensor([True, False, True, True, False])
            loss, ce, kl = masked_objective(token_terms(logits, teacher, targets), mask, 19, coefficient)
            q, p = logits.detach().softmax(-1), teacher.detach().softmax(-1)
            expected = ((q - F.one_hot(targets, 13)) + coefficient * (q - p)) * mask[:, None] / 19
            grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
            torch.testing.assert_close(grad, expected, atol=3e-8, rtol=3e-6)
            gkl = torch.autograd.grad(kl, logits)[0]
            torch.testing.assert_close(gkl, (q-p)*mask[:, None]/19, atol=3e-8, rtol=3e-6)
            self.assertIsNone(teacher.grad)

    def test_finite_difference_of_implemented_loss(self):
        logits = torch.tensor([[.2, -.3, 1.1], [-.7, .4, .6]], requires_grad=True)
        teacher = torch.tensor([[1., -.2, .1], [-.3, .8, 1.]])
        targets, mask = torch.tensor([2, 1]), torch.tensor([True, True])
        def loss(x):
            return masked_objective(token_terms(x, teacher, targets), mask, 7, 1.)[0]
        actual = torch.autograd.grad(loss(logits), logits)[0]
        numerical = torch.empty_like(logits)
        epsilon = .002
        for i in range(2):
            for j in range(3):
                plus, minus = logits.detach().clone(), logits.detach().clone()
                plus[i, j] += epsilon; minus[i, j] -= epsilon
                numerical[i, j] = (loss(plus)-loss(minus))/(2*epsilon)
        torch.testing.assert_close(actual, numerical, atol=3e-5, rtol=1e-3)

    def test_all_parameter_gradients_checkpointing_and_microbatch_accumulation(self):
        student = tiny().train()
        teacher = tiny().requires_grad_(False)
        reference = copy.deepcopy(student)
        teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
        expected_loss = direct_objective(reference, teacher, ROWS)
        expected_loss.backward()
        denominator = sum(sum(mask) for _, _, mask in ROWS)
        for chunk in (1, 2, 128):
            student.zero_grad(set_to_none=True)
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            total = 0.
            for prompt, completion, mask in ROWS:
                terms = completion_terms(student, teacher, prompt, completion, chunk)
                loss = masked_objective(terms, torch.tensor(mask), denominator, 1.)[0]
                total += float(loss.detach()); loss.backward()
            self.assertAlmostEqual(total, float(expected_loss.detach()), places=5)
            for (name, p), (other, ref) in zip(student.named_parameters(), reference.named_parameters()):
                self.assertEqual(name, other)
                torch.testing.assert_close(p.grad, ref.grad, atol=2e-7, rtol=1e-4, msg=name)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        for k, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(value, teacher_before[k]))

    def test_actual_wrapper_update_bf16_master_adam(self):
        import kl_train
        from qart.policy import MasterAdam
        student = tiny(torch.bfloat16)
        initial_parameters = [p.detach().clone() for p in student.parameters()]
        reference = copy.deepcopy(student)
        teacher = tiny(torch.bfloat16).requires_grad_(False)
        rows = [dict(source_step=1, group_id=i, sample_id=i, prompt_id=str(i),
                     finish_reason='eos', prompt_token_ids=p, completion_token_ids=c,
                     completion_loss_mask=m, group_reward_mean=.5)
                for i, (p, c, m) in enumerate(ROWS)]
        cfg = {'logit_chunk_size': 2, 'max_grad_norm': .1}
        expected_optimizer = MasterAdam(reference, 1e-4)
        expected_loss = direct_objective(reference.train(), teacher, ROWS)
        expected_loss.backward()
        expected_gradients = [p.grad.clone() for p in reference.parameters()]
        expected_info = expected_optimizer.step(1e-4, cfg['max_grad_norm'])
        captured = {}
        class RecordingAdam(MasterAdam):
            def step(self, lr, max_norm):
                captured['gradients'] = [p.grad.clone() for p in self.params]
                return super().step(lr, max_norm)
        optimizer = RecordingAdam(student, 1e-4)
        class Monitor:
            def update(self, *args, **kwargs):
                pass
        def fake_base_train(folder):
            captured['info'] = kl_train.base.update_sft(student, optimizer, rows, cfg, folder, 1,
                                                       Monitor(), lambda: None, 1e-4)
            (folder/'train_report.json').write_text(json.dumps(dict(status='TRAIN_COMPLETE',
                optimizer_steps=1, consumed_records=3, completion_tokens=7)))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'sft_steps').mkdir()
            (folder/'objective.json').write_text(json.dumps(dict(kl_coefficient=1., temperature=1.,
                teacher_checkpoint='CPU_TEST_NO_DOWNLOAD', teacher_complete_sha256='CPU_TEST')))
            with patch.object(kl_train.base, 'train', fake_base_train), \
                 patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=teacher), \
                 patch.object(torch.nn.Module, 'cuda', lambda self, *args, **kwargs: self):
                kl_train.train(folder)
            report = json.loads((folder/'train_report.json').read_text())
            self.assertTrue(report['teacher_parameters_unchanged'])
            self.assertTrue(report['teacher_gradients_absent'])
            self.assertEqual(captured['info']['tokens'], 7)
        # BF16 different projection/accumulation shapes can round differently.
        for grad, ref in zip(captured['gradients'], expected_gradients):
            torch.testing.assert_close(grad.float(), ref.float(), atol=.002, rtol=.025)
        self.assertAlmostEqual(captured['info']['loss'], float(expected_loss.detach()), places=4)
        self.assertAlmostEqual(captured['info']['grad_norm'], expected_info['grad_norm'], places=3)
        # Do not demand identical Adam updates from differently rounded BF16
        # projection shapes: small gradients near zero are amplified by Adam.
        # Instead check the ACTUAL captured gradients against the independent
        # closed-form first Adam step, including global norm clipping and eps.
        norm = torch.stack([g.float().norm() for g in captured['gradients']]).norm()
        clip = min(1., cfg['max_grad_norm']/(float(norm)+1e-6))
        max_update_error = 0.
        for actual, initial, grad in zip(optimizer.master, initial_parameters, captured['gradients']):
            g = grad.float()*clip
            expected = initial.float() - 1e-4*g/(g.abs()+1e-8)
            max_update_error = max(max_update_error, float((actual-expected).abs().max()))
            torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)
        print('CPU_WRAPPER_AUDIT', json.dumps(dict(
            max_bf16_gradient_difference=max(float((a.float()-b.float()).abs().max())
                for a, b in zip(captured['gradients'], expected_gradients)),
            max_closed_form_adam_update_error=max_update_error,
            full_gradient_parameter_count=len(captured['gradients']))))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))


if __name__ == '__main__':
    unittest.main()
