import hashlib
import json
import math
import os
import re
import time
from pathlib import Path


def advantages(rewards, eps=1e-6):
    mean = sum(rewards)/len(rewards)
    std = math.sqrt(sum((r-mean)**2 for r in rewards)/len(rewards))
    return [(r-mean)/(std+eps) if std else 0.0 for r in rewards], mean, std


def prompt_hash(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def put_immutable(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def extract_boxed(text):
    found = None
    for match in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        start, depth = match.end(), 1
        for j in range(start, len(text)):
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
                if depth == 0:
                    found = text[start:j]
                    break
    return found


def verify_answer(prediction, solution):
    from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
    gold_box = extract_boxed(solution)
    pred_box = extract_boxed(prediction)
    # Last complete boxed answer takes precedence, avoiding accidental matching
    # an intermediate number. Missing boxed answer is logged as invalid.
    if gold_box is None:
        return 0, {'error': 'invalid_gold'}
    if pred_box is None:
        return 0, {'error': 'no_boxed_answer'}
    try:
        gold = parse(r'\boxed{'+gold_box+'}', extraction_config=[LatexExtractionConfig()], parsing_timeout=2)
        pred = parse(r'\boxed{'+pred_box+'}', extraction_config=[LatexExtractionConfig()], parsing_timeout=2)
        if not gold:
            return 0, {'error': 'invalid_gold'}
        ok = bool(pred) and bool(verify(gold, pred, timeout_seconds=2))
        return int(ok), {'pred_box': pred_box, 'gold_box': gold_box, 'parsed': bool(pred)}
    except Exception as e:
        return 0, {'error': type(e).__name__, 'message': str(e)[:200]}


def prompt_text(problem):
    return 'Solve the following mathematics problem step by step. Put the final answer in \\boxed{}.\n\nProblem: '+problem+'\n\nSolution:'


def append_jsonl(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        f.flush()


def quantiles(values):
    if not values:
        return {}
    v = sorted(values)
    return {str(p): v[min(len(v)-1, round((len(v)-1)*p/100))] for p in (0,50,90,95,99,100)}
