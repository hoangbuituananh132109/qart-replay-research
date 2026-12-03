"""Read-only audit of downloaded rollout history. Does not load model weights."""
import argparse
import json
import math
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import advantages, read_json, sha256, atomic_json


def audit(folder):
    cfg = read_json(folder/'config.json')
    train = read_json(folder/'train.json')
    behavior_paths = sorted((folder/'rollouts').glob('*.behavior.parquet'))
    count, tokens, prior_updates = 0,0,0
    steps = []
    for step, path in enumerate(behavior_paths, 1):
        assert path.name == f'{step:04d}.behavior.parquet'
        lp_path = path.with_name(f'{step:04d}.training_logp.parquet')
        updated = read_json(path.with_name(f'{step:04d}.UPDATED.json'))
        for p in (path,lp_path):
            assert sha256(p) == read_json(p.with_suffix('.sha256.json'))['sha256']
        rows = pq.read_table(path).to_pylist()
        lp_rows = pq.read_table(lp_path).to_pylist()
        assert len(rows) == len(lp_rows) == cfg['prompts_per_step']*cfg['group_size']
        for group in range(cfg['prompts_per_step']):
            start = group*cfg['group_size']
            chunk = rows[start:start+cfg['group_size']]
            expected_adv, mean, std = advantages([r['reward'] for r in chunk])
            expected_prompt = train[((step-1)*cfg['prompts_per_step']+group)%len(train)]
            for j, row in enumerate(chunk):
                lp_row = lp_rows[start+j]
                assert row['source_step'] == step
                assert row['policy_version'] == prior_updates
                assert (row['group_id'],row['sample_id']) == (group,j) == (lp_row['group_id'],lp_row['sample_id'])
                assert row['prompt_id'] == expected_prompt['prompt_id']
                assert row['prompt_token_ids'] == expected_prompt['prompt_token_ids']
                assert abs(row['advantage']-expected_adv[j]) < 1e-10
                assert abs(row['group_reward_mean']-mean) < 1e-10
                assert abs(row['group_reward_std_population']-std) < 1e-10
                n = len(row['completion_token_ids'])
                assert n == len(row['behavior_logprobs']) == len(lp_row['old_training_logprobs']) == len(row['completion_loss_mask'])
                assert n > 0 and all(row['completion_loss_mask'])
                assert all(isinstance(x,int) and 0<=x<151936 for x in row['prompt_token_ids']+row['completion_token_ids'])
                assert all(math.isfinite(x) and x <= 1e-5 for x in row['behavior_logprobs']+lp_row['old_training_logprobs'])
                assert row['finish_reason'] in ('eos','length')
                if row['finish_reason'] == 'length':
                    assert n == cfg['response_tokens']
                count += 1
                tokens += n
        assert updated['step'] == step
        assert updated['optimizer_steps'] == prior_updates+(0 if updated.get('skip') else 1)
        prior_updates = updated['optimizer_steps']
        steps.append({'step':step,'optimizer_steps':prior_updates,'tokens':updated['completion_tokens']})
    result = {'status':'PASS','source_steps':len(steps),'optimizer_steps':prior_updates,
              'records':count,'completion_tokens':tokens,'scope':'all downloaded completed steps',
              'checks':['sha256','group/sample order','fixed manifest prompt cursor','policy version',
                        'original population-std advantages','token/logp/mask alignment','finite nonpositive logp',
                        'finish reason','optimizer skip accounting']}
    atomic_json(folder/'history_audit.json',result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.folder),indent=2))
