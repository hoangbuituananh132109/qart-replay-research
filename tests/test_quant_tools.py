import unittest
from quant_tools import select_calibration, distribution


class QuantTests(unittest.TestCase):
    def test_no_reward_selection_or_reordering(self):
        rows=[]
        for p in range(4):
            for sample in range(2):
                rows.append(dict(prompt_id=str(p),source_step=p+1,group_id=p,sample_id=sample,
                                 prompt_token_ids=[p],completion_token_ids=[9,8],reward=sample))
        out=select_calibration(rows,{'0','1','2','3'},count=3,max_tokens=2)
        self.assertEqual([r['prompt_id'] for r in out],['0','1','2'])
        self.assertEqual(out[1]['input_ids'],[1,9])
        self.assertTrue(all(r['sample_id']==0 for r in out))

    def test_calibration_cannot_use_test(self):
        with self.assertRaises(ValueError):
            select_calibration([{'prompt_id':'math500-0'}],set())

    def test_percentile_is_not_mean(self):
        out=distribution([1.,2.,3.,100.])
        self.assertEqual(out['p50'],2.5)
        self.assertEqual(out['mean'],26.5)
        self.assertAlmostEqual(out['p95'],85.45)
        self.assertEqual(distribution([])['n'],0)


if __name__=='__main__': unittest.main()
