"""Independent read-only audit of chronological SFT consumption and logged NLL."""
import argparse
import json
import math
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256,atomic_json
from qart.sft_data import select_correct,identities


def audit(folder,source):
    manifest=read_json(folder/'manifest.json')
    records,tokens,capped,easy=0,0,0,0
    for batch in manifest['batches']:
        step=batch['source_step']
        original=source/'rollouts'/f'{step:04d}.behavior.parquet'
        assert sha256(original)==batch['behavior_sha256']
        expected=select_correct(pq.read_table(original).to_pylist(),step)
        assert identities(expected)==batch['selected_ids']
        path=folder/'sft_steps'/f'{step:04d}.learner_pre_update.parquet'
        assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
        actual=pq.read_table(path).to_pylist()
        pending=read_json(folder/'sft_steps'/f'{step:04d}.PENDING.json')
        updated=read_json(folder/'sft_steps'/f'{step:04d}.UPDATED.json')
        assert identities(actual)==identities(expected)==pending['selected_ids']
        assert updated['optimizer_steps']==step
        numerator=0.
        for a,b in zip(actual,expected):
            assert a['source_step']==b['source_step']==step
            assert a['origin']=='sft_learner_pre_update' and b['reward']==1
            assert a['finish_reason']==b['finish_reason']
            assert a['completion_loss_mask']==b['completion_loss_mask']
            assert len(a['old_training_logprobs'])==len(b['completion_token_ids'])
            assert a['tokens']==sum(b['completion_loss_mask'])
            assert all(math.isfinite(x) and x<=1e-5 for x in a['old_training_logprobs'])
            numerator += -math.fsum(x for x,m in zip(a['old_training_logprobs'],a['completion_loss_mask']) if m)
            records+=1;tokens+=a['tokens'];capped+=b['finish_reason']=='length';easy+=b['group_reward_mean']==1
        assert sum(a['tokens'] for a in actual)==batch['tokens']==updated['tokens']==pending['tokens']
        assert abs(numerator/batch['tokens']-updated['nll'])<1e-5
        assert math.isfinite(updated['grad_norm']) and updated['grad_norm']>0
    assert (records,tokens,capped,easy)==(1845,868424,9,208)
    result={'status':'PASS','source_steps':len(manifest['batches']),'records':records,'completion_tokens':tokens,
            'correct_cap_hit_retained':capped,'all_correct_group_records_retained':easy,
            'checks':['source/parquet SHA256','exact source/group/sample order','reward1 only',
                      'original completion masks/finish reasons','learner LP length and finite values',
                      'NLL reconstructed from logged FP32 probabilities','50 single optimizer updates']}
    atomic_json(folder/'sft_history_audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.folder,a.source),indent=2))
