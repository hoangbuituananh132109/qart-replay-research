"""Only CPU tests; no GPU function, model download or research volume mounted."""
import json
from pathlib import Path
import modal

ROOT = Path(__file__).parent
base = (modal.Image.from_registry('vllm/vllm-openai:v0.33.0', add_python='3.12').entrypoint([])
        .run_commands('/usr/bin/python3 -m pip install nvidia-modelopt==0.48.0 math-verify==0.9.0 psutil==7.0.0')
        .run_commands('/usr/bin/python3 -m pip install pyarrow==19.0.1')
        .env({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
              'DO_NOT_TRACK': '1', 'VLLM_NO_USAGE_STATS': '1', 'PYTHONPATH': '/root'}))
image = base.add_local_dir(str(ROOT/'tests'), '/root/tests').add_local_dir(str(ROOT/'qart'), '/root/qart')
for name in ('replay_kl.py', 'kl_train.py', 'qat_train.py', 'qat_support.py'):
    image = image.add_local_file(str(ROOT/name), '/root/'+name)
app = modal.App('qart-kl-gradient-audit-cpu-only')

@app.function(image=image, cpu=4, memory=8192, timeout=300, retries=0,
              max_containers=1, scaledown_window=2)
def audit():
    import subprocess
    p = subprocess.run(['/usr/bin/python3', '-m', 'unittest', 'discover', '-s', '/root/tests',
                        '-p', 'test_kl_gradient_audit.py', '-v'], cwd='/root',
                       capture_output=True, text=True, timeout=240)
    return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr,
            'scope': 'CPU tiny random models; no vendor CUDA QDQ or real checkpoint evaluation'}

@app.local_entrypoint()
def main(attempt: str = 'a02'):
    result = audit.remote()
    assert attempt.isalnum()
    path = ROOT/f'local_runs/kl_loss_gradient_audit_cpu_{attempt}.json'
    assert not path.exists()
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    assert result['returncode'] == 0
