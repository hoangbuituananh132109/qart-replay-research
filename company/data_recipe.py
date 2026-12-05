"""Offline CPU data recipe. Inputs are local rows/tokenizer, never network APIs.

Benchmark filtering is lexical hygiene, not a certificate of semantic cleanliness.
Golds are preserved, not mathematically validated by this module.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import random
import re
import unicodedata

from qart.core import prompt_text

RECIPE_VERSION='qart-deepscaler-8b-data-v1'


def normalize_problem(text):
    text=unicodedata.normalize('NFKC',str(text)).casefold()
    text=re.sub(r'\\(?:left|right)\b','',text).replace('\\!','')
    return re.sub(r'\s+','',text)


def shingles(text):
    tokens=re.findall(r'\\[a-z]+|[a-z0-9]+|[^\w\s]',
                      unicodedata.normalize('NFKC',str(text)).casefold())
    return {tuple(tokens[i:i+5]) for i in range(max(0,len(tokens)-4))}


def prepare_records(raw,heldouts,encode,dev_count=1024,calib_count=512,
                    seed=42,prompt_max=2048,progress=None):
    indexed=defaultdict(list);excluded=[]
    for index,row in enumerate(raw):
        problem=row.get('problem');answer=row.get('answer')
        if not isinstance(problem,str) or not problem.strip() or answer is None or not str(answer).strip():
            excluded.append({'source_index':index,'reason':'missing_problem_or_answer'});continue
        indexed[normalize_problem(problem)].append((index,row))
    references={str(row['id']):(normalize_problem(row['problem']),shingles(row['problem'])) for row in heldouts}
    exact=defaultdict(list);inverted=defaultdict(set)
    for identity,(key,grams) in references.items():
        exact[key].append(identity)
        for gram in grams:inverted[gram].add(identity)
    accepted=[]
    for position,(key,group) in enumerate(indexed.items()):
        answers={re.sub(r'\s+','',str(row['answer'])) for _,row in group}
        if len(answers)>1:
            excluded.extend({'source_index':i,'reason':'conflicting_duplicate_answers'} for i,_ in group)
            continue
        index,row=group[0]
        excluded.extend({'source_index':i,'reason':'duplicate_question','retained_source_index':index} for i,_ in group[1:])
        if key in exact:
            excluded.append({'source_index':index,'reason':'exact_benchmark_overlap','benchmark_ids':sorted(exact[key])})
            continue
        grams=shingles(row['problem']);hits=Counter()
        for gram in grams:hits.update(inverted.get(gram,()))
        near=None
        for identity,count in sorted(hits.items()):
            ref,ref_grams=references[identity]
            if count<3 or count<.2*min(len(grams),len(ref_grams)):continue
            matcher=SequenceMatcher(None,key,ref,autojunk=False)
            if matcher.real_quick_ratio()<.90 or matcher.quick_ratio()<.90:continue
            similarity=matcher.ratio()
            if similarity>=.90:
                near={'benchmark_id':identity,'character_similarity':similarity};break
        if near is not None:
            excluded.append({'source_index':index,'reason':'near_benchmark_match',**near});continue
        prompt=prompt_text(row['problem']);ids=encode(prompt)
        if len(ids)>prompt_max:
            excluded.append({'source_index':index,'reason':'prompt_too_long','tokens':len(ids)});continue
        accepted.append({'id':f'deepscaler-{index:06d}','source_index':index,
                         'problem':row['problem'],'answer':str(row['answer']),
                         'reference_solution':row.get('solution') or '',
                         'question_sha256':hashlib.sha256(key.encode()).hexdigest(),
                         'prompt':prompt,'prompt_token_ids':ids})
        if progress and position%2000==0:progress(position,len(indexed))
    if len(accepted)<dev_count+calib_count:raise ValueError('Insufficient eligible records for disjoint dev and train calibration')
    random.Random(seed).shuffle(accepted)
    dev,train=accepted[:dev_count],accepted[dev_count:]
    calibration=random.Random(seed+1).sample(train,calib_count)
    train_keys={r['question_sha256'] for r in train};dev_keys={r['question_sha256'] for r in dev}
    assert not train_keys & dev_keys
    assert {r['id'] for r in calibration}<={r['id'] for r in train}
    audit={'status':'CPU_DATA_BUILD_PASS_NOT_TRAINING_AUTHORIZATION','recipe':RECIPE_VERSION,
           'source_records':len(raw),'train_records':len(train),'dev_records':len(dev),
           'calibration_records':len(calibration),'excluded_records':len(excluded),
           'exclusions_by_reason':dict(Counter(r['reason'] for r in excluded)),
           'split_seed':seed,'calibration_seed':seed+1,'prompt_max_tokens':prompt_max,
           'train_dev_question_hash_overlap':0,'calibration_is_train_subset':True,
           'length_policy':'exclude and log; never truncate prompts',
           'near_match_policy':'word5gram candidate >=3 and >=20% min shingle count; normalized character similarity >=0.90 -> quarantine',
           'limitations':['lexical filter does not prove absence of semantic overlap',
                          'gold expressions preserved; mathematical validation pending company verifier gate'],
           'teacher_solutions_used_for_sft':False,'gpu_used':False}
    assert len(train)+len(dev)+len(excluded)==len(raw)
    return {'train':train,'dev':dev,'calibration':calibration,'excluded':excluded,'audit':audit}
