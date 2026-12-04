"""Read saved evidence only; no torch, network, model load or checkpoint writes."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
RUNS = ROOT/'local_runs'
NEW = RUNS/'qart-replay-kl-final-s42-20261204-a01'
OLD = RUNS/'qart-sft-nvfp4-s42-20261204-a01'
RECOVERY = RUNS/'qart-recovery-qat-s42-20261204-a01'
EVAL = RUNS/'qart-kl-eval-resume-s42-20261204-a01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_train():
    metrics = {r['step']: r for r in lines(NEW/'metrics.jsonl')}
    manifest = read(NEW/'manifest.json')
    assert manifest['batches'] == read(OLD/'manifest.json')['batches']
    totals = defaultdict(float)
    steps = []
    for step in range(1, 51):
        path = f'sft_steps/{step:04d}.learner_pre_update.parquet'
        new, old = [pq.read_table(folder/path).to_pylist() for folder in (NEW, OLD)]
        assert len(new) == len(old)
        sums = defaultdict(float)
        for a, b in zip(new, old):
            for field in ('source_step', 'group_id', 'sample_id', 'prompt_id', 'completion_loss_mask', 'tokens'):
                assert a[field] == b[field], (step, field)
            mask = np.array(a['completion_loss_mask'], dtype=bool)
            lp, kl, tlp, old_lp = [np.array(v, dtype=float) for v in
                (a['old_training_logprobs'], a['teacher_to_student_kl'],
                 a['teacher_target_logprobs'], b['old_training_logprobs'])]
            assert all(v.shape == mask.shape and np.isfinite(v).all() for v in (lp, kl, tlp, old_lp))
            if step == 1:
                assert np.array_equal(lp, old_lp), 'first pre-update policy differs'
            assert mask.sum() == a['tokens'] and mask.all()
            sums['tokens'] += int(mask.sum()); sums['records'] += 1
            sums['ce'] += float(-lp[mask].sum()); sums['kl'] += float(kl[mask].sum())
            sums['teacher_nll'] += float(-tlp[mask].sum()); sums['old_ce'] += float(-old_lp[mask].sum())
            sums['negative_kl_tokens'] += int((kl[mask] < 0).sum())
            sums['negative_kl_sum'] += float(kl[mask][kl[mask] < 0].sum())
            totals['minimum_token_kl'] = min(totals['minimum_token_kl'], float(kl.min()))
            totals['maximum_token_kl'] = max(totals['maximum_token_kl'], float(kl.max()))
        n = sums['tokens']; m = metrics[step]
        errors = dict(nll=abs(m['nll']-sums['ce']/n), kl=abs(m['kl']-sums['kl']/n),
                      loss=abs(m['loss']-(sums['ce']+sums['kl'])/n))
        assert max(errors.values()) < 2e-7, (step, errors)
        assert m['teacher_gradients_absent'] and m['tokens'] == n
        totals['max_loss_reconstruction_error'] = max(totals['max_loss_reconstruction_error'], *errors.values())
        for key, value in sums.items():
            totals[key] += value
        steps.append(dict(step=step, tokens=int(n), mean_kl=sums['kl']/n,
                          old_nll=sums['old_ce']/n, new_nll=sums['ce']/n))
    assert totals['tokens'] == 868424 and totals['records'] == 1845
    n = totals['tokens']
    totals['new_token_weighted_nll'] = totals['ce']/n
    totals['old_token_weighted_nll'] = totals['old_ce']/n
    totals['teacher_target_nll'] = totals['teacher_nll']/n
    totals['new_token_weighted_kl'] = totals['kl']/n
    totals['roundoff_negative_mean_contribution'] = totals['negative_kl_sum']/n
    totals['old_sampled_action_log_ratio_teacher_minus_student'] = (totals['old_ce']-totals['teacher_nll'])/n
    totals['new_sampled_action_log_ratio_teacher_minus_student'] = (totals['ce']-totals['teacher_nll'])/n
    return dict(status='PASS', totals=dict(totals), steps=steps,
        note='Pre-update values on changing chronological batches; NOT final train-set KL. Old SFT full-vocabulary train KL was not saved.')


def audit_heldout():
    assert sha(NEW/'fidelity_fixture.json') == sha(RECOVERY/'fidelity_fixture.json')
    train_ids = set()
    source = RUNS/read(NEW/'manifest.json')['source_run']
    for path in sorted((source/'rollouts').glob('*.behavior.parquet')):
        train_ids.update(pq.read_table(path, columns=['prompt_id'])['prompt_id'].to_pylist())
    fixture_ids = {r['prompt_id'] for r in read(NEW/'fidelity_fixture.json')['rows']}
    assert train_ids and not (train_ids & fixture_ids)
    def select(folder, name):
        return {(r['prompt_id'], r['prediction_position']): r for r in lines(folder/'fidelity/positions.jsonl')
                if r['candidate'] == name and r['reference'] == 'rl_bf16_50'}
    old, new = select(RECOVERY, 'qart_50_qdq_on'), select(NEW, 'kl_replay_50_qdq_on')
    assert set(old) == set(new) and len(new) == 256
    grouped = defaultdict(list)
    rows = []
    for key in sorted(old):
        a, b = old[key], new[key]
        for field in ('prediction_position', 'completion_index', 'target_id', 'reference_token_nll'):
            assert a[field] == b[field], (key, field)
        diff = b['kl_teacher_student_nats'] - a['kl_teacher_student_nats']
        grouped[key[0]].append(diff)
        rows.append(dict(prompt_id=key[0], prediction_position=key[1],
                         old_kl=a['kl_teacher_student_nats'], new_kl=b['kl_teacher_student_nats'], delta=diff))
    prompt_means = np.array([np.mean(v) for v in grouped.values()])
    assert len(prompt_means) == 32 and all(len(v) == 8 for v in grouped.values())
    rng = np.random.default_rng(42)
    boot = prompt_means[rng.integers(0, 32, size=(50000, 32))].mean(-1)
    ranked = sorted([dict(prompt_id=p, mean_delta=float(np.mean(v)), sum_delta=sum(v))
                     for p, v in grouped.items()], key=lambda x: x['mean_delta'], reverse=True)
    return dict(status='PASS', fixture_sha256=sha(NEW/'fidelity_fixture.json'), positions=256, prompts=32,
        unique_rl_train_prompt_ids=len(train_ids), heldout_train_prompt_overlap=0,
        old_mean=float(np.mean([r['old_kl'] for r in rows])), new_mean=float(np.mean([r['new_kl'] for r in rows])),
        delta=float(prompt_means.mean()), prompt_bootstrap_95_percentile_ci=np.quantile(boot, [.025, .975]).tolist(),
        prompts_lower=int((prompt_means < 0).sum()), prompts_higher=int((prompt_means > 0).sum()),
        positions_lower=sum(r['delta'] < 0 for r in rows), positions_higher=sum(r['delta'] > 0 for r in rows),
        largest_prompt_deltas=ranked[:8], smallest_prompt_deltas=ranked[-5:],
        largest_position_deltas=sorted(rows, key=lambda r: r['delta'], reverse=True)[:8],
        note='Exploratory prompt-cluster bootstrap on frozen diagnostic only; no global policy or native-vLLM KL claim.')


def native_map(row):
    top = row['raw']['choices'][0]['logprobs']['top_logprobs'][0]
    return {int(k.removeprefix('token_id:')): float(v) for k, v in top.items()}


def audit_bridge():
    old_expected = read(RECOVERY/'fidelity/bridge_expected.json')['models']
    new_expected = read(NEW/'fidelity/bridge_expected.json')['models']
    variants = [('old_sft_nvfp4', old_expected['qart_nvfp4'], RECOVERY/'qart_nvfp4'),
                ('teacher_bf16', old_expected['teacher_bf16'], RECOVERY/'teacher_bf16'),
                ('new_sft_kl_nvfp4', new_expected['kl_replay_nvfp4'], EVAL/'kl_replay_nvfp4'),
                ('new_sft_kl_bf16', new_expected['kl_replay_bf16'], EVAL/'kl_replay_bf16')]
    result = {}
    for label, expected, folder in variants:
        raw = lines(folder/'native_prefix_probe.raw.jsonl')
        assert len(raw) == len(expected) == 8
        points = []
        for a, b in zip(expected, raw):
            for k in ('prompt_id', 'prediction_position'):
                assert a[k] == b[k]
            assert a['input_ids'] == b['raw']['choices'][0]['prompt_token_ids']
            hf, native = dict(zip(a['hf_top20_ids'], a['hf_top20_logprobs'])), native_map(b)
            shared = set(hf) & set(native); mass = sum(math.exp(hf[k]) for k in shared)
            top = max(hf, key=hf.get)
            points.append(dict(prompt_id=a['prompt_id'], prediction_position=a['prediction_position'],
                hf_top1_probability=math.exp(hf[top]), native_probability_of_hf_top1=math.exp(native[top]) if top in native else None,
                top1_agreement=top == max(native, key=native.get), shared_tokens=len(shared),
                hf_shared_mass=mass,
                hf_mass_weighted_abs_logprob_error=sum(math.exp(hf[k])*abs(hf[k]-native[k]) for k in shared)/mass))
        result[label] = dict(positions=8, top1_agreement=sum(r['top1_agreement'] for r in points),
            mean_shared_mass_weighted_abs_logprob_error=float(np.mean([r['hf_mass_weighted_abs_logprob_error'] for r in points])),
            points=points)
    return dict(status='PASS', variants=result,
                note='HF full-sequence QDQ vs native prefix+cache. Truncated top20 comparison, NOT full-vocabulary KL; cannot isolate kernel/export/cache/shape effects.')


def main():
    train = read(NEW/'train_report.json')
    assert train['teacher_parameters_unchanged']
    gate = read(NEW/'cpu_gate.json')
    checked_sources = {}
    for remote, expected in gate['code_hashes'].items():
        if remote == '/root/kl_binding.py':
            continue
        local = remote.removeprefix('/root/')
        assert sha(ROOT/local) == expected, local
        checked_sources[local] = expected
    result = dict(status='PASS', scope='Saved evidence and CPU only; no GPU submitted',
        training=audit_train(), heldout=audit_heldout(), runtime_bridge=audit_bridge(),
        teacher_frozen=dict(before=train['teacher_parameter_digest_before'], after=train['teacher_parameter_digest_after']),
        submitted_source_hash_match=checked_sources)
    dest = RUNS/'kl_saved_evidence_audit.json'
    dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(status=result['status'], training=result['training']['totals'],
        heldout={k:v for k,v in result['heldout'].items() if 'deltas' not in k},
        runtime_bridge={k:{kk:vv for kk,vv in v.items() if kk!='points'} for k,v in result['runtime_bridge']['variants'].items()}), indent=2))


if __name__ == '__main__':
    main()
