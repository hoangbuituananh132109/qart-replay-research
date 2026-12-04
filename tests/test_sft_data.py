import copy
import unittest
from qart.sft_data import select_correct


def example(sample, reward, finish='eos', advantage=0.):
    return {'source_step':1,'group_id':0,'sample_id':sample,'reward':reward,
            'prompt_id':'p0','prompt_token_ids':[3,4],
            'completion_token_ids':[5,2] if finish=='eos' else [5,6],
            'completion_loss_mask':[True,True],'finish_reason':finish,'advantage':advantage}


class SFTSelectionTests(unittest.TestCase):
    def test_correct_only_preserves_order_and_source(self):
        rows=[example(0,0),example(1,1),example(2,0),example(3,1)]
        before=copy.deepcopy(rows)
        result=select_correct(rows,1)
        self.assertEqual([r['sample_id'] for r in result],[1,3])
        self.assertEqual(rows,before)

    def test_zero_advantage_correct_and_capped_correct_stay(self):
        rows=[example(0,1,advantage=0),example(1,1,'length')]
        selected=select_correct(rows,1)
        self.assertEqual(len(selected),2)
        self.assertEqual(selected[1]['completion_token_ids'],[5,6])
        self.assertEqual(selected[1]['completion_loss_mask'],[True,True])
        self.assertEqual(selected[1]['finish_reason'],'length')

    def test_empty_correct_batch_stays_empty(self):
        self.assertEqual(select_correct([example(0,0)],1),[])

    def test_disordered_rows_rejected_instead_of_silently_sorted(self):
        with self.assertRaises(ValueError):
            select_correct([example(2,1),example(1,1)],1)

    def test_cross_step_batch_rejected(self):
        with self.assertRaises(ValueError):
            select_correct([example(0,1)],2)


if __name__=='__main__':
    unittest.main()
