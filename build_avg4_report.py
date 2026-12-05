"""Summarize the frozen protocol; never merges old greedy scores into avg@4."""
import json
import sys
from pathlib import Path

LABELS={
 'c0_bf16':'C0 BF16','c0_ptq':'C0 → PTQ NVFP4','rl_bf16':'RL BF16 cuối','rl_ptq':'RL cuối → PTQ NVFP4',
 'old_runtime_sft_bf16':'SFT BF16 (runtime cũ)','old_runtime_sft_ptq':'SFT BF16 cũ → PTQ',
 'matched_sft_bf16':'SFT BF16 (runtime khớp)','matched_sft_ptq':'SFT BF16 khớp → PTQ',
 'qat_bf16_off':'Replay QAT, BF16/QDQ off','qat_nvfp4':'Replay QAT NVFP4',
 'recovery_bf16':'Recovery QAT, BF16/QDQ off','recovery_nvfp4':'Recovery QAT NVFP4',
 'kl_bf16_off':'Replay + KL, BF16/QDQ off','kl_nvfp4':'Replay + KL NVFP4'}

def build(run_id):
 root=Path(__file__).parent;folder=root/'local_runs'/run_id
 report=json.loads((folder/'report.json').read_text());assert report['status']=='COMPLETE'
 assert report['new_optimizer_steps']==0 and len(report['variants'])==14
 lines=['# Standard-parser eval: Dev + MATH500 avg@4','',
  f'Run: `{run_id}`. No training or weight conversion. Same B200/vLLM0.33, native4k context, CC2048 across all14 exports.',
  '', 'Primary = sampled pass@1 estimated by4samples/question, temperature1.0/top_p1.0 and fixed distinct seeds.',
  'Full-reference/full-response Math-Verify0.9.0; preserves multiple gold answers and accepts unboxed expressions.',
  'Old greedy/boxed-only scores are a different protocol and are not mixed into this table.','',
  '| Bản | Dev đúng/1024 | Dev avg@4 | MATH đúng/2000 | MATH avg@4 | MATH bootstrap95% | MATH cap | Mean output |',
  '|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,entry in report['variants'].items():
  d,m=entry['dev'],entry['math500'];ci=m['prompt_bootstrap_95_percentile_ci']
  assert (d['prompts'],d['samples'],m['prompts'],m['samples'])==(256,1024,500,2000)
  lines.append(f"|{LABELS[name]}|{d['correct']}|{100*d['avg_at_4']:.2f}%|{m['correct']}|{100*m['avg_at_4']:.2f}%|{100*ci[0]:.2f}–{100*ci[1]:.2f}%|{m['cap_hit']}/2000|{m['mean_completion_tokens']:.1f}|")
 lines+=['','Intervals bootstrap questions, keeping all4 correlated samples of each question together.',
  'Pass@4 is supplementary and is not the primary avg@4. Correct counts are completed responses, not unique solved questions.','',
  '## Per-replicate MATH500 accuracy, capacity and format','',
  '| Bản | Four replicate scores | Pass@4 | No box/2000 | Parse empty/2000 | Max running | Max waiting |',
  '|---|---|---:|---:|---:|---:|---:|']
 for name,entry in report['variants'].items():
  m=entry['math500'];g=m['generation'];reps=', '.join(f'{100*a:.1f}%' for a in m['per_replica_accuracy'])
  lines.append(f"|{LABELS[name]}|{reps}|{100*m['pass_at_4']:.1f}%|{m['no_box']}|{m['parse_empty']}|{g['max_running']:.0f}|{g['max_waiting']:.0f}|")
 lines+=['','No repetition penalty, custom stopping, forced full-length output, prompt truncation or per-model tuning.',
  'The generation GPU is released before bulk CPU scoring. Native-model weights and training rewards were unchanged.',
  'Raw texts/token IDs, seeds, individual context budgets, server logs and scheduler/memory telemetry are preserved.',
  '', 'This remains a50-step, single-training-seed pilot. Avg@4 reduces sampled-evaluation uncertainty; it does not establish convergence or full-study superiority.']
 destination=root/'AVG4_SESSION_REPORT.md';destination.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 target=root/'runs'/run_id;target.mkdir(parents=True,exist_ok=True);(target/'SESSION_REPORT.md').write_text(destination.read_text(),encoding='utf-8')
 print(destination)

if __name__=='__main__':build(sys.argv[1])
