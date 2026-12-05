import unittest

from company.data_recipe import normalize_problem, prepare_records


class DataRecipeTests(unittest.TestCase):
    def rows(self,n=14):
        return [{'problem':f'Unique exercise label_{i} asks {i} plus seven?',
                 'answer':str(i+7),'solution':'reference'} for i in range(n)]

    def test_fixed_split_and_calibration_are_repeatable_and_disjoint(self):
        args=(self.rows(),[],lambda text:list(range(len(text)//8)))
        first=prepare_records(*args,dev_count=3,calib_count=2)
        second=prepare_records(*args,dev_count=3,calib_count=2)
        self.assertEqual(first,second)
        ids=lambda rows:{r['id'] for r in rows}
        self.assertFalse(ids(first['train']) & ids(first['dev']))
        self.assertLessEqual(ids(first['calibration']),ids(first['train']))
        self.assertEqual(len(first['train']),11)

    def test_normalized_overlap_and_conflicting_answers_are_excluded(self):
        self.assertEqual(normalize_problem(r'Compute \left( x + y \right)'),normalize_problem('Compute(x+y)'))
        raw=self.rows()+[{'problem':'Compute(x+y)','answer':'x+y'},
                         {'problem':'Conflicting question','answer':'1'},
                         {'problem':'Conflicting question','answer':'2'}]
        result=prepare_records(raw,[{'id':'heldout','problem':r'Compute \left(x+y\right)'}],
                               lambda _:[],dev_count=2,calib_count=2)
        reasons=[r['reason'] for r in result['excluded']]
        self.assertEqual(reasons.count('conflicting_duplicate_answers'),2)
        self.assertIn('exact_benchmark_overlap',reasons)

    def test_prompt_length_limit_is_recorded_without_truncation(self):
        raw=self.rows()+[{'problem':'LONG','answer':'1'}]
        result=prepare_records(raw,[],lambda text:[1]*3000 if 'LONG' in text else [1,2],
                               dev_count=2,calib_count=2)
        self.assertTrue(any(r['reason']=='prompt_too_long' for r in result['excluded']))
        self.assertTrue(all(len(r['prompt_token_ids'])==2 for r in result['train']))

    def test_high_similarity_benchmark_is_quarantined(self):
        problem='A bag contains 127 red marbles and 80 blue marbles. Determine the total number of marbles in the bag.'
        raw=self.rows()+[{'problem':problem.replace('127','128'),'answer':'208'}]
        result=prepare_records(raw,[{'id':'benchmark-1','problem':problem}],lambda _:[1],
                               dev_count=2,calib_count=2)
        flagged=[r for r in result['excluded'] if r['reason']=='near_benchmark_match']
        self.assertEqual(len(flagged),1)
        self.assertEqual(flagged[0]['benchmark_id'],'benchmark-1')


if __name__=='__main__':unittest.main()
