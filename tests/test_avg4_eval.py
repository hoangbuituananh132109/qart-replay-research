import unittest
from avg4_eval import request_payload, score_response, summarize

class Avg4Tests(unittest.TestCase):
    def test_four_distinct_reproducible_seeds_and_native_context(self):
        row=dict(prompt_id='q1',question_hash='a'*64,prompt_token_ids=list(range(100)))
        payloads=[request_payload(row,j) for j in range(4)]
        self.assertEqual(len({p['seed'] for p in payloads}),4)
        self.assertEqual(payloads,[request_payload(row,j) for j in range(4)])
        self.assertTrue(all(p['max_tokens']==3996 and p['temperature']==1. and p['top_p']==1. for p in payloads))
        self.assertTrue(all(not p.get('ignore_eos',False) for p in payloads))
        with self.assertRaises(ValueError):request_payload({**row,'prompt_token_ids':list(range(4096))},0)
    def test_standard_parser_plain_answer_and_last_answer(self):
        self.assertEqual(score_response('Therefore the number of divisors is 9.',r'\boxed{9}')['reward'],1)
        self.assertEqual(score_response(r'Intermediate: \boxed{9}. The final answer is \boxed{10}.',r'\boxed{9}')['reward'],0)
        self.assertEqual(score_response('The final answer is 10.',r'\boxed{9}')['reward'],0)
        self.assertEqual(score_response(r'The final answer is \boxed{\frac{1}{2}}.',r'\boxed{0.5}')['reward'],1)
    def test_gold_preserves_multiple_boxed_answers(self):
        gold=r'Thus, the possible values are $\boxed{\frac{3}{2}}$ and $\boxed{-3}.$'
        self.assertEqual(score_response(gold,gold)['reward'],1)
        self.assertEqual(score_response(r'The possible values are $\boxed{1.5}$ and $\boxed{-3}$.',gold)['reward'],1)
        self.assertEqual(score_response(r'The final answer is $\boxed{-3}$.',gold)['reward'],0)
    def test_avg_four_is_not_pass_four_and_rejects_missing_samples(self):
        rows=[dict(prompt_id=q,sample_id=j,reward=int(j<successes),finish_reason='stop',completion_tokens=10,
                   verification={'has_box':True,'pred_parsed':['x']})
              for q,successes in [('a',1),('b',3)] for j in range(4)]
        result=summarize(rows)
        self.assertEqual(result['avg_at_4'],.5)
        self.assertEqual(result['pass_at_4'],1.)
        self.assertEqual(result['per_replica_accuracy'],[1.,.5,.5,0.])
        with self.assertRaises(ValueError):summarize(rows[:-1])
        with self.assertRaises(ValueError):summarize(rows[:-1]+[rows[0]])

if __name__=='__main__':unittest.main()
