"""Standard-library-only inventory, bounded report export, and ZIP manifest checks.

No model/library install, network call, trainer, or Modal dependency is used.
GPU inventory is a read-only nvidia-smi call only with --probe-gpu.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import zipfile

PACKAGES=('torch','transformers','vllm','nvidia-modelopt','numpy','pyarrow',
          'datasets','math-verify','safetensors','pytest','psutil','accelerate')
JSON_FILES=('status.json','report.json','train_report.json','summary.json','attempt.json',
            'config.json','packages.json','environment.json','cpu_gate.json','history_audit.json',
            'sft_history_audit.json','independent_audit.json','resume_assessment.json','data_verification.json')
RAW_KEYS={'predictions','responses','examples','raw_outputs','rollouts','text','problem',
          'solution','prompt_token_ids','completion_token_ids','behavior_logprobs',
          'old_training_logprobs','token_logits','per_question'}
MAX_JSON=8*1024*1024
MAX_ARCHIVE=512*1024


def redact(text):
    text=re.sub(r'(?i)((?:Bearer|Basic)\s+)\S+',r'\1[REDACTED]',str(text))
    text=re.sub(r'\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,})',
                '[REDACTED]',text)
    return re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|password|client[_-]?secret)\s*[=:]\s*)[^\s,;]+',
                  r'\1[REDACTED]',text)


def compact(value, depth=0):
    if depth>8:
        return {'omitted':'depth limit'}
    if isinstance(value,dict):
        out={}
        omitted=[]
        for key,item in value.items():
            if key in RAW_KEYS or len(out)>=80:
                omitted.append(key);continue
            if re.search(r'(?i)(password|secret|api.?key|authorization|access.?token|refresh.?token)',key):
                out[key]='[REDACTED]'
            else:
                out[key]=compact(item,depth+1)
        if omitted:out['_omitted_fields']=omitted[:30]
        return out
    if isinstance(value,list):
        if len(value)>32:return {'omitted_list_length':len(value)}
        return [compact(v,depth+1) for v in value]
    if isinstance(value,str):
        text=redact(value)
        return text if len(text)<=600 else text[:600]+'...[truncated]'
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def tail(path, limit=32768):
    with Path(path).open('rb') as stream:
        stream.seek(0,2);length=stream.tell();stream.seek(max(0,length-limit))
        data=stream.read().decode('utf-8',errors='replace')
    return redact(data)


def preflight(repo, model=None, probe_gpu=False):
    repo=Path(repo).resolve()
    packages={}
    for name in PACKAGES:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    result={'schema':'qart-environment-v1','status':'INVENTORY_ONLY',
            'gpu_training_verified':False,'python':sys.version,'platform':sys.platform,
            'repository':str(repo),'packages':packages,'offline_required':True,
            'training_started':False,'gpu_probe_requested':probe_gpu,
            'assets_manifest_present':(repo/'HANDOFF_MANIFEST.json').is_file(),
            'model':{'provided':model is not None}}
    if (repo/'SOURCE_COMMIT.txt').is_file():
        result['source_commit']=(repo/'SOURCE_COMMIT.txt').read_text(encoding='utf-8')[:80].strip()
    if model is not None:
        model=Path(model).resolve()
        result['model'].update(path=str(model),exists=model.is_dir(),
            config_present=(model/'config.json').is_file(),
            safetensors_files=len(list(model.glob('*.safetensors'))) if model.is_dir() else 0)
        if (model/'config.json').is_file() and (model/'config.json').stat().st_size<1024*1024:
            try:
                cfg=json.loads((model/'config.json').read_text(encoding='utf-8'))
                result['model']['config']={k:cfg.get(k) for k in
                    ('model_type','architectures','torch_dtype','dtype','max_position_embeddings','quantization_config')}
            except (OSError,ValueError) as error:
                result['model']['config_error']=str(error)[:300]
    if probe_gpu:
        for name,command in [('gpu',['nvidia-smi','--query-gpu=name,uuid,memory.total,memory.used,driver_version',
                                    '--format=csv,noheader']),('topology',['nvidia-smi','topo','-m'])]:
            try:
                p=subprocess.run(command,capture_output=True,text=True,timeout=15)
                result[name]={'exit_code':p.returncode,'output':redact((p.stdout+p.stderr)[-16000:])}
            except (OSError,subprocess.TimeoutExpired) as error:
                result[name]={'error':str(error)}
    return result


def verify_manifest(root,manifest):
    root=Path(root).resolve();errors=[];checked=0
    for name,entry in manifest.get('files',{}).items():
        pure=PurePosixPath(name)
        if pure.is_absolute() or '..' in pure.parts or ':' in name or '\\' in name:
            errors.append('unsafe path: '+name);continue
        path=root.joinpath(*pure.parts)
        if path.is_symlink() or root not in path.resolve().parents:
            errors.append('unsafe resolved path: '+name);continue
        if not path.is_file():errors.append('missing file: '+name);continue
        if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:
            errors.append('hash/size mismatch: '+name)
        checked+=1
    if not manifest.get('files'):errors.append('manifest has no files')
    return {'status':'FAIL' if errors else 'PASS','checked':checked,'errors':errors,
            'source_commit':manifest.get('source_commit'),'scope':'FILE_INTEGRITY_ONLY'}


def export_report(run_dir,output_dir):
    source=Path(run_dir).resolve();output=Path(output_dir)
    if not source.is_dir():raise FileNotFoundError(source)
    output.mkdir(parents=True,exist_ok=False)
    result={'schema':'qart-small-report-v1','evidence_scope':'SELF_REPORTED_RUN_ARTIFACTS',
            'run_id':source.name,'snapshots':{},'source_files':{},'warnings':[],
            'metrics_tail':[],'raw_data_included':False,'weights_included':False}
    for name in JSON_FILES:
        path=source/name
        if path.is_symlink():result['warnings'].append(name+': symlink skipped');continue
        if not path.is_file():continue
        size=path.stat().st_size
        if size>MAX_JSON:
            result['warnings'].append(name+': larger than8MiB; not parsed');continue
        result['source_files'][name]={'sha256':digest(path),'bytes':size}
        try:result['snapshots'][name]=compact(json.loads(path.read_text(encoding='utf-8')))
        except (ValueError,OSError) as error:result['warnings'].append(name+': '+str(error)[:250])
    for name in ('metrics.jsonl','resources.jsonl'):
        path=source/name
        if path.is_file() and not path.is_symlink():
            lines=tail(path,65536).splitlines()[-50:]
            rows=[]
            for line in lines:
                try:rows.append(compact(json.loads(line)))
                except ValueError:result['warnings'].append(name+': incomplete tail line skipped')
            result['metrics_tail' if name=='metrics.jsonl' else 'resources_tail']=rows[-50:]
    logs=[]
    for name in ('train.log','export.log','server.log','stderr.log'):
        path=source/name
        if path.is_file() and not path.is_symlink():logs.append('### '+name+'\n\n```text\n'+tail(path,16000)+'\n```')
    for name in ('ASSESSMENT.md','RESUME_ASSESSMENT.md'):
        path=source/name
        if path.is_file() and not path.is_symlink():logs.append('### '+name+'\n\n'+tail(path,16000))
    # Keep full aggregate scalars in JSON; deterministic payload ceiling.
    payload=json.dumps(result,ensure_ascii=False,allow_nan=False).encode()
    if len(payload)>256*1024:
        result['resources_tail']=result.get('resources_tail',[])[-3:]
        result['metrics_tail']=result['metrics_tail'][-10:]
        result['warnings'].append('tail rows reduced to respect report size budget')
    dump(output/'summary.json',result)
    note=('# QART small report\n\nRun: '+redact(source.name)+'\n\n'
          'Evidence: selected self-reported files, not independent execution proof. '
          'Counts/metrics are in summary.json; raw outputs, weights and full histories are omitted.\n\n'
          'Warnings: '+json.dumps(result['warnings'],ensure_ascii=False)+'\n\n'+'\n\n'.join(logs))
    (output/'REPORT.md').write_text(note,encoding='utf-8')
    archive=output/'report.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('summary.json','REPORT.md'):z.write(output/name,name)
    if archive.stat().st_size>MAX_ARCHIVE:
        raise ValueError('report exceeds512KiB; retained local files, do not transmit until reduced')
    return {'archive':str(archive),'archive_bytes':archive.stat().st_size,
            'sha256':digest(archive),'summary':str(output/'summary.json')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    pre=sub.add_parser('preflight');pre.add_argument('--model',type=Path)
    pre.add_argument('--probe-gpu',action='store_true');pre.add_argument('--output',type=Path,required=True)
    report=sub.add_parser('report');report.add_argument('--run-dir',type=Path,required=True)
    report.add_argument('--output',type=Path,required=True)
    verify=sub.add_parser('verify');verify.add_argument('--root',type=Path,default=Path('.'))
    verify.add_argument('--manifest',default='HANDOFF_MANIFEST.json')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if args.action=='preflight':
        args.output.mkdir(parents=True,exist_ok=False)
        dump(args.output/'environment.json',preflight(root,args.model,args.probe_gpu))
        print(json.dumps(export_report(args.output,args.output/'small-report')))
    elif args.action=='report':print(json.dumps(export_report(args.run_dir,args.output)))
    else:
        manifest=json.loads((args.root/args.manifest).read_text(encoding='utf-8'))
        result=verify_manifest(args.root,manifest);print(json.dumps(result))
        if result['status']!='PASS':raise SystemExit(2)


if __name__=='__main__':main()
