"""Read-only paired audits and compact reports; no fitting or training."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from qart.core import read_json,atomic_json,sha256
from audit_sft_history import audit
from recovery_diagnostics import QART_RUN,MATCHED_RUN
SOURCE='qart-bf16-s42-20261204-a03'

def replay_ratios(folder,source):
    chunks=[];by_step=[]
    for step in range(1,51):
        original=pq.read_table(source/'rollouts'/f'{step:04d}.behavior.parquet').to_pylist()
        table={(r['group_id'],r['sample_id'],r['prompt_id']):r for r in original}
        rows=pq.read_table(folder/'sft_steps'/f'{step:04d}.learner_pre_update.parquet').to_pylist();current=[]
        for r in rows:
            b=table[(r['group_id'],r['sample_id'],r['prompt_id'])]
            delta=np.array(r['old_training_logprobs'],dtype=np.float64)-np.array(b['behavior_logprobs'],dtype=np.float64)
            mask=np.array(b['completion_loss_mask'],dtype=bool);current.append(delta[mask])
        x=np.concatenate(current);chunks.append(x)
        by_step.append({'step':step,'n':len(x),'mean_logratio':float(x.mean()),
                        'outside_08_12':float(((x<math.log(.8))|(x>math.log(1.2))).mean())})
    x=np.concatenate(chunks)
    return {'scope':'Logged learner pre-update vs historical sampled-token behavior LP; not KL or actual PG training',
            'tokens':len(x),'mean_logratio':float(x.mean()),
            'q05_q50_q95_logratio':np.quantile(x,[.05,.5,.95]).tolist(),
            'outside_08_12':float(((x<math.log(.8))|(x>math.log(1.2))).mean()),'by_step':by_step}

def main():
    p=argparse.ArgumentParser();p.add_argument('run_id');a=p.parse_args()
    root=Path(__file__).parent;local=root/'local_runs';folder=local/a.run_id
    report=read_json(folder/'report.json');assert report['status']=='COMPLETE'
    history=audit(folder,local/SOURCE);assert history==report['history_validation']
    fidelity=read_json(folder/'fidelity/report.json');assert fidelity['status']=='COMPLETE'
    assert fidelity['clean_export']['gpu_smoke_logit_error']==0
    previous=read_json(local/MATCHED_RUN/'comparison_summary.json')
    variants={**previous['variants'],**{n:v for n,v in report['variants'].items() if 'evals' in v}}
    locations={n:folder/n for n in ('recovery_bf16','recovery_nvfp4')}
    locations.update(qart_nvfp4=local/QART_RUN/'sft_nvfp4_forward',
                     teacher_bf16=local/'qart-grpo-ptq-nvfp4-s42-20261204-a01/grpo_bf16')
    rows={}
    for name,path in locations.items():
        rows[name]={}
        for split,count in [('dev',256),('math500',500)]:
            f=path/f'{split}.parquet';assert sha256(f)==read_json(f.with_suffix('.sha256.json'))['sha256']
            data=pq.read_table(f).to_pylist();assert len(data)==count and all(r['error'] is None for r in data)
            rows[name][split]={r['prompt_id']:r for r in data}
            assert len(rows[name][split])==count
    pairs={}
    for name,x,y in [('recovery_to_qart','recovery_nvfp4','qart_nvfp4'),
                      ('teacher_to_recovery','teacher_bf16','recovery_nvfp4'),
                      ('teacher_to_recovery_bf16','teacher_bf16','recovery_bf16')]:
        pairs[name]={}
        for split in ('dev','math500'):
            left,right=rows[x][split],rows[y][split];assert left.keys()==right.keys()
            for pid in left:assert left[pid]['prompt_token_ids']==right[pid]['prompt_token_ids']
            pairs[name][split]={'wrong_to_right':sum(left[k]['reward']==0 and right[k]['reward']==1 for k in left),
                'right_to_wrong':sum(left[k]['reward']==1 and right[k]['reward']==0 for k in left),
                'net':sum(right[k]['reward']-left[k]['reward'] for k in left)}
            pair=pairs[name][split];n=pair['wrong_to_right']+pair['right_to_wrong'];tail=min(pair['wrong_to_right'],pair['right_to_wrong'])
            pair['discordant']=n
            pair['mcnemar_exact_two_sided_p']=min(1.,2*sum(math.comb(n,i) for i in range(tail+1))*2.**(-n)) if n else 1.
    for n in ('recovery_nvfp4','qart_nvfp4'):
        assert 'Using CutlassNvFp4LinearKernel' in (folder/n/'server.log').read_text(encoding='utf-8')
    assert 'Using CutlassNvFp4LinearKernel' not in (folder/'recovery_bf16/server.log').read_text(encoding='utf-8')
    ratios={n:replay_ratios(path,local/SOURCE) for n,path in [('qart',local/QART_RUN),('recovery',folder)]}
    # Unweighted top20 LP error overemphasizes tiny tail probabilities. Audit
    # probability-weighted error and confidence before interpreting the bridge.
    expected=read_json(folder/'fidelity/bridge_expected.json')['models'];bridge_mass={}
    for name,reference in expected.items():
        native=[json.loads(line) for line in (folder/name/'native_prefix_probe.raw.jsonl').read_text().splitlines()]
        observations=[]
        for expected_row,native_row in zip(reference,native):
            assert expected_row['prompt_id']==native_row['prompt_id'] and expected_row['prediction_position']==native_row['prediction_position']
            h=dict(zip(expected_row['hf_top20_ids'],expected_row['hf_top20_logprobs']))
            v={int(k.removeprefix('token_id:')):lp for k,lp in native_row['raw']['choices'][0]['logprobs']['top_logprobs'][0].items()}
            shared=set(h)&set(v);mass=math.fsum(math.exp(h[k]) for k in shared)
            observations.append({'prompt_id':expected_row['prompt_id'],'hf_top1_probability':math.exp(max(h.values())),
                'shared_hf_probability_mass':mass,
                'probability_weighted_abs_lp_error':math.fsum(math.exp(h[k])*abs(h[k]-v[k]) for k in shared)/mass})
        bridge_mass[name]={'n':len(observations),'rows':observations,
            'mean_probability_weighted_abs_lp_error':sum(r['probability_weighted_abs_lp_error'] for r in observations)/len(observations),
            'min_hf_top1_probability':min(r['hf_top1_probability'] for r in observations)}
    atomic_json(folder/'native_bridge_mass_audit.json',bridge_mass)
    before=read_json(local/'recovery_billing_before.json');after=read_json(local/'recovery_billing_after.json')
    delta=float(after['metered_cost_breakdown']['ephemeral_apps'])-float(before['metered_cost_breakdown']['ephemeral_apps'])
    assert read_json(local/'recovery_containers_after.json')==[]
    summary={'status':'PASS','variants':variants,'paired':pairs,'history':history,'historical_ratios':ratios,
             'fidelity':fidelity,'native_probes':report['native_probes'],'native_bridge_mass_audit':bridge_mass,'account_compute_snapshot_delta_usd':delta,
             'shutdown':'container list empty; app stopped; final GPU memory5MiB'}
    atomic_json(folder/'comparison_summary.json',summary)
    lines=['# Same-history recovery QAT and fidelity report','',
        'One seed; same 1,845 correct responses, 868,424 tokens, 50 chronological optimizer updates. '
        'QART starts at original C0; recovery starts at final BF16 RL checkpoint with fresh optimizer. '
        'Both receive normal NVFP4 calibration on identical 128 train records. This compares initialization/calibration strategies, '
        'not an isolated curriculum or data-source effect.','',
        '|Variant|Dev/256|MATH/500|','|---|---:|---:|']
    for n,v in variants.items():
        lines.append(f"|{n}|{v['evals']['dev']['correct']}|{v['evals']['math500']['correct']}|")
    pair=pairs['recovery_to_qart']['math500']
    lines+=['','## Diễn giải chính','',
        'Dùng chính dữ liệu RL để QAT là một đối chứng hợp lệ. Ở đây cả hai nhánh dùng đúng cùng lịch sử rollout đúng; '
        'chỉ khác khởi tạo và hiệu chuẩn thông thường theo khởi tạo đó. Vì thế lượt này chưa tách được giá trị của '
        'lịch sử RL so với dữ liệu tĩnh do teacher cuối sinh ra.','',
        'Trên lượt này, từ gốc tốt hơn ở MATH500 nhưng hậu RL tốt hơn ở Dev. '
        f"Hai bản NVFP4 khác đúng/sai ở {pair['discordant']}/500 câu; chênh lệch ròng {pair['net']} câu. "
        f"McNemar exact hai phía p={pair['mcnemar_exact_two_sided_p']:.4f}; chưa có bằng chứng về ưu thế của khởi tạo từ gốc. "
        'Đây là kiểm định ghép cặp theo câu trên một seed, không đo biến thiên giữa các lần train.','',
        'SFT trên rollout đúng học các hành động được chọn, không trực tiếp khớp toàn bộ phân phối teacher. '
        'KL trung bình không giảm đều khi train; kết quả hiện tại không chứng minh đã giảm tổng sai số lượng tử '
        'hay đi lại đúng đường cập nhật GRPO.','',
        'Probe native có top1 trùng HF ở 8/8 prefix mỗi model. MAE logprob không trọng số nhạy với đuôi xác suất; '
        'MAE có trọng số xác suất ở phần top20 chung vẫn khoảng 0,09–0,13 nats với NVFP4, so với 0,002–0,005 ở BF16. '
        'Năm prefix gần như tất định; ba prefix còn lại vẫn có dịch chuyển xác suất đáng kể. Đây chỉ là cầu nối runtime hẹp. Bảng KL chính là HF/QDQ, '
        'không được gọi là full-vocabulary KL của vLLM native hay kết luận tương đương phân phối triển khai.']
    lines+=['','## Fixed-prefix full-vocabulary diagnostics','',
        '32 uniformly selected heldout Dev prompts ×8positions on final-BF16 native responses; no reward filtering. '
        'All candidates share prefix/token positions. Full-vocabulary conditional KL is computed with HF SDPA; '
        'it is not a global policy KL or proof of free-running behavioral identity.','',
        '|Candidate vs final RL BF16|KL teacher→student (nats)|Top1 agreement|Top20 overlap|Teacher-token NLL|',
        '|---|---:|---:|---:|---:|']
    for n in ('rl_bf16_0','rl_bf16_25','qart_25_qdq_on','qart_50_qdq_on','qart_50_qdq_off',
              'recovery_0_qdq_on','recovery_25_qdq_on','recovery_50_qdq_on','recovery_50_qdq_off'):
        key=n+'__vs__rl_bf16_50'
        if key in fidelity['comparisons']:v=fidelity['comparisons'][key]
        else:
            # Early anchors were collected before final anchor. Reverse the
            # already measured full-vocabulary KL, not a top-k approximation.
            assert n in ('rl_bf16_0','rl_bf16_25')
            reverse=fidelity['comparisons']['rl_bf16_50__vs__'+n]
            v={**reverse,'kl_teacher_student_nats':reverse['kl_student_teacher_nats'],
               'teacher_token_nll':reverse['reference_token_nll']}
        lines.append(f"|{n}|{v['kl_teacher_student_nats']['mean']:.6f}|{v['top1_agreement']['mean']:.3%}|"
                     f"{v['top20_overlap_fraction']['mean']:.3%}|{v['teacher_token_nll']['mean']:.6f}|")
    lines+=['','## Quantization perturbation at identical learned weights','',
        '|Candidate|KL BF16-off→QDQ-on (nats)|Top1 agreement|','|---|---:|---:|']
    for kind,steps in [('qart',(25,50)),('recovery',(0,25,50))]:
        for s in steps:
            v=fidelity['comparisons'][f'{kind}_{s}_qdq_on__vs__{kind}_{s}_qdq_off']
            lines.append(f"|{kind}_{s}|{v['kl_teacher_student_nats']['mean']:.6f}|{v['top1_agreement']['mean']:.3%}|")
    lines+=['','## Native serving bridge','',
        'Eight one-token probes per loaded model; native top20 versus HF expected top20. This is not full native KL.','',
        '|Model|Top1 agreement|Shared top20|Shared-token logprob MAE|','|---|---:|---:|---:|']
    for n,v in report['native_probes'].items():
        lines.append(f"|{n}|{v['top1_agreement']:.3%}|{v['shared_top20']:.3f}|{v['shared_logprob_mae']:.6f}|")
    lines+=['','Five of these eight native bridge prefixes are nearly deterministic; matching argmax here is a limited bridge. '
            'Unweighted tail-token logprob MAE is not a probability-mass-weighted divergence.','',
            '|Model|Min HF top1 probability|Mean shared-mass-weighted absolute LP error|','|---|---:|---:|']
    for n,v in bridge_mass.items():lines.append(f"|{n}|{v['min_hf_top1_probability']:.8f}|{v['mean_probability_weighted_abs_lp_error']:.8g}|")
    lines+=['','## Logged historical likelihood ratios','',
        'These are along actual SFT paths, not actual off-policy GRPO paths. All-correct groups are retained for SFT '
        'but their native group-relative GRPO advantages are zero. No negative-trajectory gradients were replayed.','',
        '|Path|Tokens|Outside [0.8,1.2]|Logratio q05/median/q95|','|---|---:|---:|---|']
    for n,v in ratios.items():lines.append(f"|{n}|{v['tokens']}|{v['outside_08_12']:.3%}|{v['q05_q50_q95_logratio']}|")
    lines+=['','## Provenance and limits','',
        f"Run `{a.run_id}`, pippa5/snowleopard132109; one B200; wall{report['wall_s']/60:.2f}min. "
        'Exact gate/code/package hashes, fixtures, per-position raw metrics, native responses and resource traces are preserved. '
        'No existing full benchmark was rerun. Scores are not proof that replay retraces RL gradients or that post-hoc QAT is inherently inferior.','',
        'Fresh optimizer and normal calibration occur in both QAT strategies; diagnostic observations have not selected learning hyperparameters. '
        'Single training seed and only32diagnostic prompts; no general behavioral-preservation or superiority claim.','',
        f"Compute account snapshot delta${delta:.4f}; includes preparation/reconciliation, not a per-function invoice. "
        'No running containers after completion; appap-7ghMbSRgSMivMROHDm97l5 stopped. '
        'Final GPU snapshot 5 MiB. Exact mounted source is archived in provenance/recovery_a01_exact_files.zip, '
        'with byte hashes matching the CPU gate. Model weights remain in the Modal volume; only26.53MB evidence downloaded.']
    lines+=['','Exact ModelOpt 0.48 source was also inspected on CPU after GPU shutdown. '
        '`TensorQuantizer._fake_quantize` passes `_get_amax(inputs)` to the dynamic-block operator; '
        '`_get_amax` uses an `_amax` buffer when present and computes a dynamic reduction otherwise. '
        'The native/QDQ discrepancy has not been assigned a root cause or repaired. '
        'No training or serving code was changed after measurement; the CPU inspection source and raw output are preserved.']
    (root/'RECOVERY_SESSION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','paired':pairs,'native_probes':report['native_probes']},indent=2))

if __name__=='__main__':main()
