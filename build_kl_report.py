"""Read-only matched SFT/KL audits and evidence report; never selects a model."""
import argparse,json,math
from pathlib import Path
import pyarrow.parquet as pq
from qart.core import read_json,sha256,atomic_json
from audit_sft_history import audit
from kl_runner import audit_kl,QART_RUN,RECOVERY,SOURCE_RUN

def score_rows(directory,split,count):
    path=directory/f'{split}.parquet';assert sha256(path)==read_json(path.with_suffix('.sha256.json'))['sha256']
    rows=pq.read_table(path).to_pylist()
    assert len(rows)==count and all(r['error'] is None for r in rows)
    result={r['prompt_id']:r for r in rows};assert len(result)==count
    return result

def paired(first,second):
    assert first.keys()==second.keys()
    for key in first:assert first[key]['prompt_token_ids']==second[key]['prompt_token_ids']
    wins=sum(first[k]['reward']==0 and second[k]['reward']==1 for k in first)
    losses=sum(first[k]['reward']==1 and second[k]['reward']==0 for k in first)
    discord=wins+losses
    p=min(1.,2*sum(math.comb(discord,i) for i in range(min(wins,losses)+1))*2.**(-discord)) if discord else 1.
    return {'wrong_to_right':wins,'right_to_wrong':losses,'net':wins-losses,
            'discordant':discord,'mcnemar_exact_two_sided_p':p}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');parser.add_argument('--eval-run');args=parser.parse_args()
    root=Path(__file__).parent;local=root/'local_runs';folder=local/args.run_id
    eval_folder=local/args.eval_run if args.eval_run else folder
    report=read_json(eval_folder/'report.json');assert report['status']=='COMPLETE'
    if args.eval_run:assert report['eval_only'] and report['new_optimizer_steps']==0 and report['source_training_run']==args.run_id
    history=audit(folder,local/SOURCE_RUN);kl_audit=audit_kl(folder)
    assert history==report['history_validation'] and kl_audit==report['kl_validation']
    assert report['train']['teacher_parameters_unchanged'] and report['train']['teacher_gradients_absent']
    assert report['train']['teacher_parameter_digest_before']==report['train']['teacher_parameter_digest_after']
    baseline=local/QART_RUN;previous=local/RECOVERY
    reference=read_json(folder/'baseline_receipts.json')
    assert sha256(baseline/'report.json')==reference['sft_report_sha256']
    assert sha256(previous/'report.json')==reference['recovery_report_sha256']
    assert sha256(folder/'manifest.json')==sha256(baseline/'manifest.json')
    assert sha256(folder/'calibration_manifest.json')==sha256(baseline/'calibration_manifest.json')
    assert sha256(folder/'fidelity_fixture.json')==sha256(previous/'fidelity_fixture.json')
    fidelity=read_json(folder/'fidelity/report.json');old_fidelity=read_json(previous/'fidelity/report.json')
    assert fidelity['status']=='COMPLETE' and fidelity['clean_export']['gpu_smoke_logit_error']==0
    old_variants=read_json(previous/'comparison_summary.json')['variants']
    variants={**old_variants,**report['variants']}
    places={'sft_nvfp4_forward':baseline/'sft_nvfp4_forward',
        'qat_qdq_off_bf16':local/'qart-matched-bf16-qat-off-s42-20261204-a01/qat_qdq_off_bf16',
        'grpo_bf16':local/'qart-grpo-ptq-nvfp4-s42-20261204-a01/grpo_bf16',
        'kl_replay_nvfp4':eval_folder/'kl_replay_nvfp4','kl_replay_bf16':eval_folder/'kl_replay_bf16'}
    tables={name:{split:score_rows(p,split,n) for split,n in [('dev',256),('math500',500)]} for name,p in places.items()}
    for name,sets in tables.items():
        for split,rows in sets.items():assert sum(r['reward'] for r in rows.values())==variants[name]['evals'][split]['correct']
    pairs={name:{s:paired(tables[left][s],tables[right][s]) for s in ('dev','math500')} for name,left,right in [
        ('sft_to_kl_native','sft_nvfp4_forward','kl_replay_nvfp4'),
        ('sft_to_kl_bf16','qat_qdq_off_bf16','kl_replay_bf16'),
        ('teacher_to_kl_native','grpo_bf16','kl_replay_nvfp4')]}
    assert 'Using CutlassNvFp4LinearKernel' in (eval_folder/'kl_replay_nvfp4/server.log').read_text(encoding='utf-8')
    assert 'Using CutlassNvFp4LinearKernel' not in (eval_folder/'kl_replay_bf16/server.log').read_text(encoding='utf-8')
    old_kl=old_fidelity['comparisons']['qart_50_qdq_on__vs__rl_bf16_50']['kl_teacher_student_nats']['mean']
    new_kl=fidelity['comparisons']['kl_replay_50_qdq_on__vs__rl_bf16_50']['kl_teacher_student_nats']['mean']
    counts=variants['kl_replay_nvfp4']['evals']
    promotion={'mean_hf_qdq_kl_lower':new_kl<old_kl,'native_math500_at_least326':counts['math500']['correct']>=326}
    promotion['both_conditions']=all(promotion.values())
    stats={}
    for name,directory in [('sft',baseline),('sft_plus_kl',folder)]:
        metrics=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
        assert len(metrics)==50
        stats[name]={'update_wall_s':sum(r['update_total_s'] for r in metrics),
            'token_weighted_mean_nll':sum(r['nll']*r['tokens'] for r in metrics)/868424,
            'peak_training_allocated_gib':max(r['peak_allocated_gib'] for r in metrics)}
        if name=='sft_plus_kl':stats[name]['token_weighted_mean_kl']=sum(r['kl']*r['tokens'] for r in metrics)/868424
    native_mass={};expect=read_json(folder/'fidelity/bridge_expected.json')['models']
    for name,expected in expect.items():
        native=[json.loads(line) for line in (eval_folder/name/'native_prefix_probe.raw.jsonl').read_text().splitlines()]
        errors=[]
        for wanted,got in zip(expected,native):
            assert wanted['prompt_id']==got['prompt_id'] and wanted['prediction_position']==got['prediction_position']
            h=dict(zip(wanted['hf_top20_ids'],wanted['hf_top20_logprobs']))
            v={int(k.removeprefix('token_id:')):lp for k,lp in got['raw']['choices'][0]['logprobs']['top_logprobs'][0].items()}
            shared=set(h)&set(v);mass=math.fsum(math.exp(h[k]) for k in shared)
            errors.append(math.fsum(math.exp(h[k])*abs(h[k]-v[k]) for k in shared)/mass)
        native_mass[name]={'positions':len(errors),'mean_shared_mass_weighted_abs_logprob_error':sum(errors)/len(errors)}
    before=read_json(local/('kl_eval_billing_before.json' if args.eval_run else 'kl_gpu_billing_before.json'))
    after=read_json(local/('kl_eval_billing_after.json' if args.eval_run else 'kl_billing_after.json'))
    cost=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    assert read_json(local/('kl_eval_containers_after.json' if args.eval_run else 'kl_containers_after.json'))==[]
    result={'status':'PASS','variants':variants,'history':history,'kl_history':kl_audit,'paired':pairs,
        'fidelity':fidelity,'baseline_fidelity':old_fidelity,'smoke':read_json(folder/'kl_smoke_terms.json'),
        'compute':stats,'native_runtime_bridge':native_mass,'exploratory_promotion_rule':promotion,
        'account_compute_snapshot_delta_usd':cost,'gpu_shutdown':'container list empty',
        'source_training_run':args.run_id,'eval_run':args.eval_run,'new_optimizer_steps_on_resume':report.get('new_optimizer_steps')}
    atomic_json(eval_folder/'comparison_summary.json',result)
    lines=['# Replay NVFP4: SFT versus SFT + final-teacher KL','',
        '2026-12-04, Asia/Bangkok. One seed; exact original C0, 1,845 correct historical records, '
        '868,424 completion-loss tokens, 50 chronological optimizer updates. Same runtime, calibration and optimizer. '
        'Only objective changes: CE + 1×KL(teacher||student), T=1, full vocabulary and identical completion mask. '
        'Teacher is frozen final-RL BF16 step50. No GRPO or moving-teacher experiment was run.','',
        '|Variant|Dev /256|MATH500 /500|','|---|---:|---:|']
    for name in ('grpo_bf16','grpo_ptq','qat_qdq_off_bf16','sft_nvfp4_forward','kl_replay_bf16','kl_replay_nvfp4'):
        v=variants[name]['evals'];lines.append(f"|{name}|{v['dev']['correct']}|{v['math500']['correct']}|")
    pair=pairs['sft_to_kl_native']['math500']
    old_gap=variants['qat_qdq_off_bf16']['evals']['math500']['correct']-variants['sft_nvfp4_forward']['evals']['math500']['correct']
    new_gap=variants['kl_replay_bf16']['evals']['math500']['correct']-variants['kl_replay_nvfp4']['evals']['math500']['correct']
    lines+=['','## Diễn giải kết quả','',
        'Lượt resume chỉ eval hai export đã có: không train, không hiệu chuẩn lại, không chọn checkpoint mới. '
        'Hai bản có cùng dữ liệu, thứ tự, số update, calibration digest và runtime như thiết kế.','',
        'NVFP4 SFT+KL đạt 207/256 Dev và 331/500 MATH500, so với SFT cũ 201/256 và 326/500. '
        f"Trên MATH500 có {pair['wrong_to_right']} câu sai→đúng và {pair['right_to_wrong']} câu đúng→sai; "
        f"{pair['discordant']} câu khác kết quả, net +{pair['net']}; McNemar exact p={pair['mcnemar_exact_two_sided_p']:.4f}. "
        'Một seed và một lượt greedy eval chưa đủ để khẳng định ưu thế.','',
        f"KL heldout HF/QDQ tăng {100*(new_kl/old_kl-1):.2f}% so với SFT; quy tắc pilot đã chốt không đạt vì mục tiêu fidelity. "
        'Đây là KL trên 32 Dev prompt ×8 vị trí, không phải full native vLLM KL; không kết luận QAD nói chung không hiệu quả.','',
        f"MATH500 khi tắt QDQ tăng 347→357, còn NVFP4 tăng 326→331. Chênh lệch BF16-off với NVFP4 trong từng nhánh "
        f"là {old_gap} câu ở SFT và {new_gap} câu ở SFT+KL. Vì vậy chưa có bằng chứng rằng KL đã giảm mất mát do quant "
        'trên tập này, dù điểm native nhỉnh hơn. Không điều chỉnh lambda hay mở thêm thí nghiệm trong lượt này.']
    lines+=['','## Teacher fidelity at identical heldout positions','',
        'Same frozen 32 Dev prompts ×8 positions on final-BF16 responses, no reward filtering. '
        'Full-vocabulary KL is HF/QDQ teacher-forced evidence, not global policy KL or full native vLLM KL. '
        'No model selection or lambda tuning uses these observations.','',
        '|Candidate vs final BF16|KL teacher→student (nats)|Top1 agreement|Top20 overlap|Teacher-token NLL|',
        '|---|---:|---:|---:|---:|']
    entries=[('SFT50 QDQ-on',old_fidelity['comparisons']['qart_50_qdq_on__vs__rl_bf16_50'])]
    entries += [(f'SFT+KL{s} QDQ-{mode}',fidelity['comparisons'][f'kl_replay_{s}_qdq_{mode}__vs__rl_bf16_50'])
                for s in (0,25,50) for mode in ('on','off')]
    for name,m in entries:lines.append(f"|{name}|{m['kl_teacher_student_nats']['mean']:.7f}|{m['top1_agreement']['mean']:.3%}|"
        f"{m['top20_overlap_fraction']['mean']:.3%}|{m['teacher_token_nll']['mean']:.7f}|")
    lines+=['',f"HF/QDQ heldout KL change: {old_kl:.7f} → {new_kl:.7f} ({100*(new_kl/old_kl-1):+.2f}%).",
        f"Exploratory promotion rule (KL lower and native MATH≥326): {promotion['both_conditions']}. "
        'This is one prespecified pilot decision, not confirmation of superiority or noninferiority.','',
        '## Paired native outcomes','',
        '|Comparison (first→second)|Split|Wrong→right|Right→wrong|Net|Discordant|Exact McNemar p|',
        '|---|---|---:|---:|---:|---:|---:|']
    for name,sets in pairs.items():
        for split,m in sets.items():lines.append(f"|{name}|{split}|{m['wrong_to_right']}|{m['right_to_wrong']}|{m['net']}|{m['discordant']}|{m['mcnemar_exact_two_sided_p']:.5f}|")
    lines+=['','All accuracy counts use the same natural-EOS/max3072 policy. '
        f"MATH500 cap hits: SFT NVFP4 {variants['sft_nvfp4_forward']['evals']['math500']['cap_hit']}/500; "
        f"SFT+KL NVFP4 {variants['kl_replay_nvfp4']['evals']['math500']['cap_hit']}/500. "
        'No cap was changed or length penalty added. A cap-hit completion is not evidence that its reasoning is intrinsically wrong.']
    smoke=result['smoke'];lines+=['','## Smoke and compute','',
        f"Probe: {smoke['probe_parameter']}, first {smoke['probe_tokens']} completion tokens of one smoke record. "
        f"CE gradient norm {smoke['ce_gradient_norm']:.6f}; KL {smoke['kl_gradient_norm']:.6f}; "
        f"ratio {smoke['gradient_norm_ratio']:.4f}; cosine {smoke['gradient_cosine']:.4f}. "
        'These are local probe gradients, not total-network contribution estimates. '
        'Original student weights/buffers/RNG are restored and optimizer reset before 50 updates. '
        'Teacher parameter digests are bitwise unchanged and teacher gradients absent throughout.','',
        '|Training arm|Update wall (s)|Token-weighted NLL|Peak allocated (GiB)|','|---|---:|---:|---:|']
    for name,s in stats.items():lines.append(f"|{name}|{s['update_wall_s']:.2f}|{s['token_weighted_mean_nll']:.6f}|{s['peak_training_allocated_gib']:.3f}|")
    lines+=['',f"Additional teacher scoring: {kl_audit['teacher_forward_tokens']:,} full input tokens in training; "
        f"{kl_audit['completion_loss_tokens']:,} completion positions contribute KL. Calibration/smoke are separate. "
        'Same update/token budget is not equal compute: the teacher adds forward and projection work.','',
        '## Native boundary and provenance','',
        'The two new models receive stock vLLM0.33 CC500 Dev256+MATH500, natural EOS/max3072, '
        'max-model-len4096, utilization0.96, same scheduler and no prefix caching. '
        'NVFP4 uses native CutlassNvFp4LinearKernel on B200; training uses ModelOpt QDQ/STE with BF16 arithmetic. '
        'Eight native one-token/top20 probes per already loaded model are saved; these are not full native KL.','',
        json.dumps(native_mass,ensure_ascii=False), '',
        f"Training run `{args.run_id}`; evaluation run `{args.eval_run or args.run_id}`; "
        f"pippa5/snowleopard132109; one B200, evaluation-worker wall {report['wall_s']/60:.2f} min. "
        f"Account compute snapshot delta ${cost:.4f} (may reconcile, not a per-function invoice). "
        'The resumed execution performs zero optimizer updates and reuses completed diagnostics and exact exported weights. '
        'No containers running after completion. Raw outputs, per-token KL/target logprobs, all history audits, '
        'teacher and checkpoint hashes, CPU gates, exact mounted source and resource/billing evidence are retained. '
        'Model weights stay in Modal. No older full benchmark was repeated.','',
        'One seed and 32 diagnostic prompts; no claim of universal behavioral preservation, convergence, '
        'optimal lambda, curriculum benefit, or the unique value of historical data versus final-teacher data.']
    (root/'KL_REPLAY_SESSION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','mean_kl_before':old_kl,'mean_kl_after':new_kl,'paired':pairs,
                      'promotion_rule':promotion,'compute':stats,'cost_snapshot_delta':cost},indent=2))

if __name__=='__main__':main()
