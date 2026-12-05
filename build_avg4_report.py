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
 audit=json.loads((folder/'independent_audit.json').read_text())
 lines+=['','## Paired MATH500 differences (right minus left)','',
  '| Comparison | Difference, percentage points | Paired prompt-bootstrap95% |',
  '|---|---:|---:|']
 for left,right in [('matched_sft_ptq','qat_nvfp4'),('rl_ptq','qat_nvfp4'),('recovery_nvfp4','qat_nvfp4'),('qat_nvfp4','kl_nvfp4')]:
  a=audit['pairs'][left+'__to__'+right+'_math500'];ci=a['bootstrap95']
  lines.append(f"|{LABELS[left]} → {LABELS[right]}|{100*a['right_minus_left']:+.2f}|{100*ci[0]:+.2f} to {100*ci[1]:+.2f}|")
 lines+=['','These are exploratory within-pilot intervals, not confirmation across training seeds or a correction for multiple comparisons.',
  '', '## Interpretation and evidence limits', '',
  'CONFIRMED:14existing exports,42,336complete responses, identical prompts/seeds/serve controls, one physical B200, all contexts<=4096, zero optimizer steps. Independent audit PASS.',
  '', 'EXPLORATORY: replay NVFP4 exceeds RL→PTQ by5.10points and matched BF16-SFT→PTQ by2.80points on MATH500. Original-init replay and final-RL-init recovery have nearly identical point estimates. KL adds1.60points on MATH500 with an interval including zero; its Dev increase is4.59points (paired interval1.17–8.20).',
  '', 'Quantization-gap caution: matched BF16-SFT46.15→40.55 loses5.60points; replay shadow48.40→43.35 loses5.05points; KL shadow49.80→44.95 loses4.85points. The0.55point improvement in quantization gap over matched SFT has interval[-2.40,+3.55]; the0.20point KL gap change has interval[-2.85,+3.25]. Better native task score does not yet isolate reduced quantization error from a better underlying learned policy.',
  '', 'FAILED / INCOMPLETE: no unresolved generation/scoring failure. CPU preflight exposed loss of multi-answer gold in the old last-box-only extraction; fixed before GPU submission. Old training rewards and old score artifacts remain unchanged.',
  '', 'HIGHEST VERIFIED RUNG: R5 pilot with a complete matched evaluation. Full convergence, multiple training seeds, scale-up and broad behavioral fidelity remain unverified.',
  '', 'RECOMMENDED NEXT: discuss a converged BF16-RL run and frozen controls for the next study. No further training or GPU job is launched by this report.']
 before=json.loads((root/'local_runs/avg4_billing_before_20261205.json').read_text())
 after=json.loads((root/'local_runs/avg4_billing_after_20261205.json').read_text())
 cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
 gen=json.loads((folder/'generation_report.json').read_text())
 running=max(v[s]['generation']['max_running'] for v in report['variants'].values() for s in ('dev','math500'))
 lines+=['','## Compute, shutdown and provenance','',
  f'GPU generation{gen["wall_s"]/60:.2f}minutes; CPU scoring{report["scoring_wall_s"]:.2f}seconds. Observed peak running{running:.0f}requests. Account compute snapshot delta${cost:.6f}of credit, not an invoice or isolated per-function bill.',
  'GPU app ap-JkbrTLIXyIUfIquca9firL stopped2026-12-05 11:02:38Bangkok before CPU scoring. CPU app ap-7Nob6pm58TOl3pYC6FY8zR stopped11:06:24. Final container inventory[]. Final GPU snapshot5MiB, utilization0.',
  'Physical GPU GPU-1fc76f57-cf95-02fc-a76b-9c29164f1367; driver620.70.06, driver CUDA interface13.5; pinned torch2.14.0+cu130, transformers5.20.2, vLLM0.33.0, ModelOpt0.48.0, Math-Verify0.9.0.',
  f'Raw evidence and all28Parquet score files: local_runs/{run_id}/ and Modal volume qart-bf16-20261204:/eval_runs/{run_id}/. Model weights remain on Modal. Exact-source archive: provenance/avg4_exact_mounts_20261205_a01.zip.',
  'Protocol: avg4_protocol_20261205.json. Integrity/paired audit: audit_avg4_results.py and independent_audit.json. Raw server/scheduler/resource logs, generation/scoring receipts and billing/shutdown snapshots are retained.']
 destination=root/'AVG4_SESSION_REPORT.md';destination.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 target=root/'runs'/run_id;target.mkdir(parents=True,exist_ok=True);(target/'SESSION_REPORT.md').write_text(destination.read_text(),encoding='utf-8')
 print(destination)

if __name__=='__main__':build(sys.argv[1])
