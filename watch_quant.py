"""Read-only Modal Volume watcher. Never starts or retries GPU work."""
import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--prefix',choices=('quant_runs','qat_runs'),default='quant_runs')
    args=parser.parse_args()
    os.environ['MODAL_PROFILE']='pippa5'
    import modal
    volume=modal.Volume.from_name('qart-bf16-20261204')
    local=Path(__file__).parent/'local_runs'/args.run_id
    local.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            raw=b''.join(volume.read_file(f'{args.prefix}/{args.run_id}/status.json'))
            state=json.loads(raw); (local/'status.json').write_bytes(raw)
            print(json.dumps(state),flush=True)
            with (local/'status_history.jsonl').open('a') as f:
                f.write(json.dumps({'observed_utc':time.time(),**state})+'\n')
            if state.get('status') in ('COMPLETE','FAIL'): return
        except Exception as exc: print('WATCH_READ',repr(exc),flush=True)
        time.sleep(20)


if __name__=='__main__': main()
