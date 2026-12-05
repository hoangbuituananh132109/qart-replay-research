"""Read-only live volume monitor for the current task, not a scheduled job."""
import argparse,json,time
from pathlib import Path
import modal

def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');parser.add_argument('--phase',choices=['generation','score'],default='generation')
    args=parser.parse_args();volume=modal.Volume.from_name('qart-bf16-20261204')
    local=Path('local_runs')/args.run_id;local.mkdir(exist_ok=True);previous=None
    prefix='eval_runs/'+args.run_id+'/'
    def fetch(name):
        value=b''.join(volume.read_file(prefix+name));(local/name).parent.mkdir(parents=True,exist_ok=True)
        (local/name).write_bytes(value);return json.loads(value)
    while True:
        try:
            state=fetch('status.json' if args.phase=='generation' else 'scoring_status.json')
            key=(state.get('variant'),state.get('phase'),state.get('split'),state.get('completed'))
            if key!=previous:
                print('AVG4_LIVE',json.dumps(state),flush=True);previous=key
            final='generation_report.json' if args.phase=='generation' else 'report.json'
            try:
                result=fetch(final)
                if result.get('status')=='COMPLETE':print('AVG4_PHASE_COMPLETE',args.phase,flush=True);return
            except FileNotFoundError:pass
            try:
                failure=fetch('failure.json');print('AVG4_FAILURE',json.dumps(failure),flush=True);raise SystemExit(1)
            except FileNotFoundError:pass
        except FileNotFoundError:pass
        except SystemExit:raise
        except Exception as e:print('AVG4_MONITOR_RETRY',repr(e),flush=True)
        time.sleep(15)

if __name__=='__main__':main()
