"""Read-only local watcher. Never submits GPU work or retries training."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--profile', default='pippa5')
    parser.add_argument('--interval', type=int, default=45)
    args = parser.parse_args()
    os.environ['MODAL_PROFILE'] = args.profile
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    import modal
    volume = modal.Volume.from_name('qart-bf16-20261204')
    folder = Path(__file__).parent/'local_runs'/args.run_id
    folder.mkdir(parents=True, exist_ok=True)
    errors = 0
    while True:
        try:
            raw = b''.join(volume.read_file(f'runs/{args.run_id}/status.json'))
            state = json.loads(raw)
            (folder/'status.json').write_bytes(raw)
            with open(folder/'status_history.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'observed_utc':time.time(),**state})+'\n')
            print(json.dumps(state, ensure_ascii=False), flush=True)
            errors = 0
            if state['phase'] in ('COMPLETE','FAILED'):
                for name in ('report.json','metrics.jsonl','eval_metrics.jsonl','attempt.json','packages.txt','nvidia-smi.txt'):
                    try:
                        (folder/name).write_bytes(b''.join(volume.read_file(f'runs/{args.run_id}/{name}')))
                    except Exception as e:
                        print('OPTIONAL_FETCH',name,repr(e),flush=True)
                return
        except Exception as e:
            errors += 1
            print(json.dumps({'watcher_error':repr(e),'consecutive_errors':errors,'utc':time.time()}),flush=True)
            if errors >= 10:
                raise
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
