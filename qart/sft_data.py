"""Frozen chronological selection for correct-only SFT; never shuffles rows."""
from pathlib import Path
from qart.core import read_json, sha256, atomic_json


def select_correct(rows, source_step):
    prior = None
    selected = []
    for row in rows:
        key = (row['group_id'], row['sample_id'])
        if row['source_step'] != source_step or (prior is not None and key <= prior):
            raise ValueError('source step/order mismatch')
        prior = key
        if row['reward'] == 1:
            selected.append(row)
    return selected


def identities(rows):
    return [[r['group_id'],r['sample_id'],r['prompt_id']] for r in rows]


def load_selected(source, batch):
    import pyarrow.parquet as pq
    path = source/'rollouts'/f'{batch["source_step"]:04d}.behavior.parquet'
    if sha256(path) != batch['behavior_sha256']:
        raise ValueError('source behavior checksum changed')
    rows = select_correct(pq.read_table(path).to_pylist(), batch['source_step'])
    if identities(rows) != batch['selected_ids']:
        raise ValueError('selected chronology changed')
    return rows


def prepare_sft(root, sft_config):
    import pyarrow.parquet as pq
    source = root/'runs'/sft_config['source_run']
    report = read_json(source/'report.json')
    if report['status'] != 'COMPLETE' or report['history_validation'] != 'PASS':
        raise ValueError('source run not complete/audited')
    initial = source/'checkpoints'/'step_0000'
    receipt = read_json(initial/'COMPLETE.json')
    for name, info in receipt['files'].items():
        assert sha256(initial/name) == info['sha256'], name
    cfg = {**read_json(source/'config.json'), **sft_config}
    batches, total, tokens, capped, eos, all_correct = [],0,0,0,0,0
    for step in range(1, cfg['steps']+1):
        path = source/'rollouts'/f'{step:04d}.behavior.parquet'
        digest = sha256(path)
        assert digest == read_json(path.with_suffix('.sha256.json'))['sha256']
        updated = source/'rollouts'/f'{step:04d}.UPDATED.json'
        assert read_json(updated)['step'] == step
        raw = pq.read_table(path).to_pylist()
        assert len(raw) == cfg['prompts_per_step']*cfg['group_size']
        selected = select_correct(raw, step)
        n_tokens = 0
        for row in selected:
            n = len(row['completion_token_ids'])
            assert n == len(row['completion_loss_mask']) == len(row['behavior_logprobs'])
            assert n > 0 and all(row['completion_loss_mask'])
            assert len(row['prompt_token_ids'])+n <= 4096
            n_tokens += sum(row['completion_loss_mask'])
            capped += row['finish_reason']=='length'
            eos += row['finish_reason']=='eos'
            all_correct += row['group_reward_mean']==1
        batches.append({'source_step':step,'behavior_sha256':digest,
                        'source_updated_sha256':sha256(updated),
                        'selected_ids':identities(selected),'count':len(selected),'tokens':n_tokens})
        total += len(selected); tokens += n_tokens
    assert (total,tokens,capped,eos,all_correct)==(1845,868424,9,1836,208)
    for name in ('dev','math500'):
        assert sha256(source/f'{name}.json') == read_json(source/'metadata.json')['manifest_sha256'][name]
    manifest = {'source_run':sft_config['source_run'],'source_report_sha256':sha256(source/'report.json'),
                'initial_checkpoint':str(initial),'initial_complete_sha256':sha256(initial/'COMPLETE.json'),
                'config':cfg,'selected_records':total,'completion_tokens':tokens,'cap_positive':capped,
                'eos_positive':eos,'from_all_correct_groups':all_correct,'batches':batches,
                'selection':'reward == 1; preserve source/group/sample order; preserve observed masks/EOS',
                'reference_initial':{k:v for k,v in report['evals'].items() if k.endswith('step0')},
                'reference_rl':{k:v for k,v in report['evals'].items() if k.endswith('step50')}}
    atomic_json(root/'sft_prepared'/'manifest.json', manifest)
    return manifest
