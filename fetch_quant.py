"""Fetch small evidence only; keep model weights on Modal."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--prefix',choices=('quant_runs','qat_runs','eval_runs'),default='quant_runs')
    args=parser.parse_args()
    os.environ['MODAL_PROFILE']='pippa5'
    import modal
    volume=modal.Volume.from_name('qart-bf16-20261204')
    prefix=f'{args.prefix}/{args.run_id}'
    local=Path(__file__).parent/'local_runs'/args.run_id
    entries=[]
    for entry in volume.iterdir(prefix,recursive=True):
        path=entry.path
        if entry.type.name != 'FILE': continue
        relative=path.removeprefix(prefix+'/')
        if any(part.endswith('_checkpoint') for part in Path(relative).parts) and Path(relative).name not in ('config.json','hf_quant_config.json'):
            continue
        if relative.startswith('checkpoints/') and not relative.endswith('COMPLETE.json'):
            continue
        if entry.size > 100*1024**2: raise ValueError(f'unexpected large evidence file: {path}')
        entries.append((path,relative))
    def fetch(pair):
        path,relative=pair
        target=local/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(b''.join(volume.read_file(path)))
        return {'path':relative,'bytes':target.stat().st_size}
    with ThreadPoolExecutor(max_workers=6) as pool:
        saved=list(pool.map(fetch,entries))
    print(json.dumps({'files':len(saved),'bytes':sum(x['bytes'] for x in saved),'saved':saved},indent=2))


if __name__=='__main__': main()
