"""Read-only analysis of saved evals. Repetition flags are descriptive, not rescoring."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
RUNS = ROOT/'local_runs'
VARIANTS = {
    'c0_bf16': ('qart-ptq-c0-nvfp4-s42-20261204-a01', 'bf16'),
    'c0_ptq': ('qart-ptq-c0-nvfp4-s42-20261204-a01', 'nvfp4'),
    'rl_bf16': ('qart-grpo-ptq-nvfp4-s42-20261204-a01', 'grpo_bf16'),
    'rl_ptq': ('qart-grpo-ptq-nvfp4-s42-20261204-a01', 'grpo_ptq'),
    'old_runtime_sft_bf16': ('qart-sft-nvfp4-s42-20261204-a01', 'sft_bf16'),
    'old_runtime_sft_ptq': ('qart-sft-nvfp4-s42-20261204-a01', 'sft_bf16_ptq'),
    'matched_sft_bf16': ('qart-matched-bf16-qat-off-s42-20261204-a01', 'matched_sft_bf16'),
    'matched_sft_ptq': ('qart-matched-bf16-qat-off-s42-20261204-a01', 'matched_sft_ptq'),
    'qat_bf16_off': ('qart-matched-bf16-qat-off-s42-20261204-a01', 'qat_qdq_off_bf16'),
    'qat_nvfp4': ('qart-sft-nvfp4-s42-20261204-a01', 'sft_nvfp4_forward'),
    'recovery_bf16': ('qart-recovery-qat-s42-20261204-a01', 'recovery_bf16'),
    'recovery_nvfp4': ('qart-recovery-qat-s42-20261204-a01', 'recovery_nvfp4'),
    'kl_bf16_off': ('qart-kl-eval-resume-s42-20261204-a01', 'kl_replay_bf16'),
    'kl_nvfp4': ('qart-kl-eval-resume-s42-20261204-a01', 'kl_replay_nvfp4'),
}


def boxes(text):
    result = []
    for match in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        start, depth = match.end(), 1
        for pos in range(start, len(text)):
            depth += (text[pos] == '{') - (text[pos] == '}')
            if depth == 0:
                result.append(text[start:pos]); break
    return result


def repetition(ids, text):
    ids = list(ids)
    if ids and ids[-1] in (151643, 151645):
        ids.pop()
    tail = ids[-1024:]
    longest, period = 0, None
    for size in range(1, min(128, len(tail)//4)+1):
        unit = tail[-size:]; repeats = 1
        while size*(repeats+1) <= len(tail) and tail[-size*(repeats+1):-size*repeats] == unit:
            repeats += 1
        span = repeats*size
        if repeats >= 4 and span >= 128 and span > longest:
            longest, period = span, size
    counts = Counter(tuple(ids[i:i+32]) for i in range(max(0, len(ids)-31)))
    total = sum(counts.values())
    duplicate_fraction = 1-len(counts)/total if total else 0.
    max_occurrences = max(counts.values(), default=0)
    high_duplicate = len(ids) >= 256 and duplicate_fraction >= .30 and max_occurrences >= 4
    return dict(flag=bool(longest or high_duplicate), exact_tail_span=longest,
                exact_tail_period=period, duplicate_32gram_fraction=duplicate_fraction,
                max_32gram_occurrences=max_occurrences)


def analyze(rows):
    result, descriptions = {}, []
    for row in rows:
        rep = repetition(row['completion_token_ids'], row['text'])
        ver = row.get('verification') or json.loads(row.get('verification_json') or '{}')
        box = boxes(row['text']); gold = boxes(row['solution'])
        norm = lambda s: re.sub(r'\s+', '', s)
        earlier_gold_later_changed = bool(gold and len(box) > 1 and
            any(norm(b) == norm(gold[-1]) for b in box[:-1]) and norm(box[-1]) != norm(gold[-1]))
        detail = dict(prompt_id=row['prompt_id'], correct=bool(row['reward']),
                      capped=row['finish_reason'] == 'length', finish_reason=row['finish_reason'],
                      tokens=len(row['completion_token_ids']), repetition=rep,
                      verification=ver, boxes=box[-4:], earlier_exact_gold_later_changed=earlier_gold_later_changed)
        result[row['prompt_id']] = (row, detail)
        descriptions.append(detail)
    n = len(rows)
    count = lambda pred: sum(bool(pred(r)) for r in descriptions)
    lengths = np.array([r['tokens'] for r in descriptions])
    summary = dict(n=n, correct=count(lambda r: r['correct']),
        capped=count(lambda r: r['capped']), capped_wrong=count(lambda r: r['capped'] and not r['correct']),
        capped_correct=count(lambda r: r['capped'] and r['correct']),
        repetition_flag=count(lambda r: r['repetition']['flag']),
        repetition_wrong=count(lambda r: r['repetition']['flag'] and not r['correct']),
        capped_and_repetition=count(lambda r: r['capped'] and r['repetition']['flag']),
        stopped_and_repetition=count(lambda r: not r['capped'] and r['repetition']['flag']),
        wrong_neither_capped_nor_repetition=count(lambda r: not r['correct'] and not r['capped'] and not r['repetition']['flag']),
        no_box=count(lambda r: r['verification'].get('error') == 'no_boxed_answer'),
        no_box_and_capped=count(lambda r: r['verification'].get('error') == 'no_boxed_answer' and r['capped']),
        earlier_exact_gold_later_changed=count(lambda r: r['earlier_exact_gold_later_changed'] and not r['correct']),
        mean_tokens=float(lengths.mean()), median_tokens=float(np.median(lengths)),
        p95_tokens=float(np.quantile(lengths, .95)), max_tokens=int(lengths.max()),
        max_prompt_tokens=max(len(r['prompt_token_ids']) for r in rows),
        api_errors=sum(bool(r.get('error')) for r in rows),
        verification_errors=dict(Counter(r['verification'].get('error') or 'normal' for r in descriptions)))
    examples = []
    for category, predicate in [('capped_loop', lambda d: d['capped'] and d['repetition']['flag']),
                                ('capped_nonloop', lambda d: d['capped'] and not d['repetition']['flag']),
                                ('stopped_loop', lambda d: not d['capped'] and d['repetition']['flag']),
                                ('earlier_gold_overwritten', lambda d: d['earlier_exact_gold_later_changed'] and not d['correct'])]:
        picked = sorted([pair for pair in result.values() if predicate(pair[1])], key=lambda p: p[1]['tokens'], reverse=True)[:3]
        for row, detail in picked:
            examples.append(dict(category=category, **detail, problem=row['problem'],
                text_head=row['text'][:650], text_tail=row['text'][-1800:]))
    return result, summary, examples


def pair_compare(left, right):
    assert set(left) == set(right)
    categories = Counter(); examples = []; common_prefixes = []
    for key in left:
        a, da = left[key]; b, db = right[key]
        assert a['question_hash'] == b['question_hash'] and a['prompt_token_ids'] == b['prompt_token_ids']
        if da['correct'] == db['correct']:
            continue
        categories['flips'] += 1
        categories['right_wins' if db['correct'] else 'left_wins'] += 1
        categories['either_capped'] += da['capped'] or db['capped']
        categories['either_repetition'] += da['repetition']['flag'] or db['repetition']['flag']
        categories['neither_capped_nor_repetition'] += not (da['capped'] or db['capped'] or da['repetition']['flag'] or db['repetition']['flag'])
        common = 0
        for x, y in zip(a['completion_token_ids'], b['completion_token_ids']):
            if x != y: break
            common += 1
        common_prefixes.append(common)
        if len(examples) < 4:
            examples.append(dict(prompt_id=key, left_correct=da['correct'], right_correct=db['correct'],
                common_prefix_tokens=common, left_tokens=da['tokens'], right_tokens=db['tokens'],
                left_box=da['boxes'][-1:] or [], right_box=db['boxes'][-1:] or []))
    return dict(counts=dict(categories), flip_common_prefix_median=float(np.median(common_prefixes)), examples=examples)


def main():
    loaded, summaries, examples = {}, {}, {}
    for name, (run, variant) in VARIANTS.items():
        for split in ('dev', 'math500'):
            path = RUNS/run/variant/f'{split}.parquet'
            rows = pq.read_table(path).to_pylist()
            data, summary, ex = analyze(rows)
            loaded[name, split] = data; summaries[name+'_'+split] = dict(path=str(path), **summary)
            examples[name+'_'+split] = ex
    source = RUNS/'qart-bf16-s42-20261204-a03/eval'
    for step in (0, 50):
        for split in ('dev', 'math500'):
            path = source/f'{split}_step{step}.parquet'
            rows = pq.read_table(path).to_pylist()
            data, summary, ex = analyze(rows)
            name = f'hf_step{step}'
            loaded[name, split] = data; summaries[name+'_'+split] = dict(path=str(path), **summary)
            examples[name+'_'+split] = ex
    pairs = {}
    for a, b, kind in [('c0_bf16', 'c0_ptq', 'different_precision'), ('rl_bf16', 'rl_ptq', 'different_precision'),
                       ('qat_nvfp4', 'kl_nvfp4', 'different_trained_weights'),
                       ('hf_step0', 'c0_bf16', 'same_checkpoint_different_runtime'),
                       ('hf_step50', 'rl_bf16', 'same_checkpoint_different_runtime')]:
        for split in ('dev', 'math500'):
            pairs[a+'__'+b+'_'+split] = dict(kind=kind, **pair_compare(loaded[a, split], loaded[b, split]))
    result = dict(scope='Existing outputs only; no generation, no rescoring, no GPU',
        repetition_definition='Exact periodic suffix >=128 tokens with >=4 copies and period1..128, OR duplicate32gram fraction>=.30 and max occurrence>=4 and length>=256; descriptive heuristic, manually inspect examples.',
        summaries=summaries, pairs=pairs, examples=examples)
    output = RUNS/'eval_output_audit_20261205.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    for key, row in summaries.items():
        if key.endswith('math500'):
            print(key, {k: row[k] for k in ('correct','capped','capped_wrong','repetition_flag','capped_and_repetition','stopped_and_repetition','no_box','earlier_exact_gold_later_changed','wrong_neither_capped_nor_repetition','mean_tokens','p95_tokens')})
    for key, pair in pairs.items():
        if key.endswith('math500'):
            print('PAIR', key, pair['counts'], pair['flip_common_prefix_median'])


if __name__ == '__main__':
    main()
