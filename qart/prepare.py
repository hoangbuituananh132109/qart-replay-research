import collections
import importlib.metadata
import json
import random
import re
import time
from pathlib import Path

from qart.core import atomic_json, extract_boxed, prompt_hash, prompt_text, sha256, verify_answer


def prepare_all(root, config_path):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download, HfApi
    from transformers import AutoTokenizer
    cfg = json.loads(config_path.read_text())
    cache = root/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    print('CPU_PREP: pinned model download (no GPU)', flush=True)
    model_dir = snapshot_download(cfg['model'], revision=cfg['revision'], cache_dir=str(cache/'hf'),
                                 ignore_patterns=['*.bin', '*.msgpack', '*.h5', '*.gguf'])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    print('CPU_PREP: pinned MATH train + reporting benchmark', flush=True)
    ds = load_dataset(cfg['dataset'], revision=cfg['dataset_revision'], cache_dir=str(cache/'datasets'))
    api = HfApi()
    test_repo = 'HuggingFaceH4/MATH-500'
    test_revision = api.dataset_info(test_repo).sha
    test = load_dataset(test_repo, revision=test_revision, split='test', cache_dir=str(cache/'datasets'))
    test_hashes = {prompt_hash(row['problem']) for row in test}
    buckets, seen = collections.defaultdict(list), set()
    removed = collections.Counter()
    for index, row in enumerate(ds['train']):
        problem, solution = row['problem'], row['solution']
        ph = prompt_hash(problem)
        levels = re.findall(r'\d+', str(row.get('level', '')))
        level = int(levels[-1]) if levels else 5
        if level > 4:
            removed['level5'] += 1
            continue
        ids = tokenizer.encode(prompt_text(problem), add_special_tokens=False)
        if ph in test_hashes or ph in seen:
            removed['duplicate_or_reporting_overlap'] += 1
            continue
        if len(ids) > cfg['prompt_tokens'] or not extract_boxed(solution):
            removed['prompt_limit_or_missing_gold'] += 1
            continue
        seen.add(ph)
        buckets[(str(row.get('type', 'unknown')),level)].append({
            'prompt_id': f'math-train-{index}', 'source_index': index, 'problem': problem,
            'solution': solution, 'level': level, 'subject': row.get('type', 'unknown'),
            'question_hash': ph, 'prompt_token_ids': ids})
    rng = random.Random(cfg['seed'])
    for rows in buckets.values():
        rng.shuffle(rows)
    # One seeded, balanced manifest fixed before any policy rollout. Never
    # reshuffle this order during training or replay.
    ordered = []
    keys = sorted(buckets)
    while len(ordered) < cfg['train_samples']+cfg['dev_samples']:
        for key in keys:
            if buckets[key]:
                ordered.append(buckets[key].pop())
        if not any(buckets.values()):
            raise RuntimeError('not enough eligible prompts')
    train = ordered[:cfg['train_samples']]
    dev = ordered[cfg['train_samples']:cfg['train_samples']+cfg['dev_samples']]
    for row in train+dev:
        _, info = verify_answer(row['solution'], row['solution'])
        if info.get('error') == 'invalid_gold':
            raise RuntimeError(f'invalid gold: {row["prompt_id"]}')
    reporting = []
    for i, row in enumerate(test):
        gold = row.get('solution') or r'\boxed{'+str(row['answer'])+'}'
        if not extract_boxed(gold):
            gold = r'\boxed{'+str(row['answer'])+'}'
        reporting.append({'prompt_id': f'math500-{i}', 'problem': row['problem'], 'solution': gold,
                          'question_hash': prompt_hash(row['problem']),
                          'prompt_token_ids': tokenizer.encode(prompt_text(row['problem']), add_special_tokens=False)})
    assert not ({r['question_hash'] for r in train} & {r['question_hash'] for r in dev+reporting})
    locked = root/'prepared'
    locked.mkdir(exist_ok=True)
    for name, rows in [('train',train),('dev',dev),('math500',reporting)]:
        atomic_json(locked/f'{name}.json', rows)
    atomic_json(locked/'config.json', cfg)
    packages = {x: importlib.metadata.version(x) for x in ('torch','transformers','math-verify','datasets','pyarrow','accelerate')}
    metadata = {'model_dir': model_dir, 'config': cfg, 'test_repo': test_repo, 'test_revision': test_revision,
                'source_dataset_rows': {k: len(v) for k,v in ds.items()}, 'removed': dict(removed),
                'manifest_sha256': {k: sha256(locked/f'{k}.json') for k in ('train','dev','math500')},
                'packages': packages, 'prepared_at': time.time(), 'no_gpu': True}
    atomic_json(locked/'metadata.json', metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata
