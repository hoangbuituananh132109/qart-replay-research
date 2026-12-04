import unittest
import torch
from fidelity_metrics import compare


class DistributionTests(unittest.TestCase):
    def test_identical_distributions_have_zero_kl_and_full_agreement(self):
        x=torch.arange(48,dtype=torch.float32).reshape(2,24).log_softmax(-1)
        out=compare(x,x,torch.tensor([23,0]))
        self.assertTrue(torch.equal(out['kl_teacher_student_nats'],torch.zeros(2)))
        self.assertTrue(torch.equal(out['top1_agreement'],torch.ones(2)))
        self.assertTrue(torch.equal(out['top20_overlap_fraction'],torch.ones(2)))
        torch.testing.assert_close(out['teacher_top5_mass_student'],out['teacher_top5_mass_reference'])

    def test_full_kl_uses_the_entire_vocabulary(self):
        p=torch.tensor([[.2]*3+[.4/21]*21],dtype=torch.float64);q=p.clone()
        q[0,22]-=.005;q[0,23]+=.005
        out=compare(p.log(),q.log(),torch.tensor([0]))
        expected=(p*(p.log()-q.log())).sum(-1)
        torch.testing.assert_close(out['kl_teacher_student_nats'],expected)
        self.assertGreater(float(out['kl_teacher_student_nats'][0]),0.)


if __name__=='__main__':unittest.main()
