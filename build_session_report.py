"""Build a human report from persisted evidence; never calls a GPU endpoint."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).parent
run_id = 'qart-bf16-s42-20261204-a03'
data = ROOT/'local_runs'/run_id
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
report = read(data/'report.json')
summary = read(data/'summary.json')
audit = read(data/'history_audit.json')
meta = read(data/'metadata.json')
billing = read(ROOT/'local_runs/billing_final.json')
metrics = [json.loads(x) for x in (data/'metrics.jsonl').read_text().splitlines()]
checkpoints = [json.loads(x) for x in (data/'checkpoint_metrics.jsonl').read_text().splitlines()]
ev = report['evals']
start = read(data/'attempt.json')['started_utc']
ended = report['ended_utc']
tz = ZoneInfo('Asia/Bangkok')
fmt = lambda t: datetime.fromtimestamp(t,tz).strftime('%Y-%m-%d %H:%M:%S %z')
assert report['status']=='COMPLETE' and report['history_validation']==audit['status']=='PASS'
assert report['source_steps']==audit['source_steps']==50
assert report['rollout_records']==audit['records']==3200
paired = summary['paired_evaluation']
weighted_clip = sum(x['initial_effective_clip_fraction']*x['completion_tokens'] for x in metrics)/summary['completion_tokens']
text = f'''# QART — báo cáo collector RL BF16, 2026-12-04

**Hoàn tất 50/50 source steps và 50 optimizer updates. GPU đã kết thúc; chưa chạy replay hoặc quant.**

Model: **Qwen/Qwen2.5-Math-1.5B Base**, một L40S cá nhân thuê trên Modal,
profile **pippa5 / snowleopard132109**. Đây là pilot một seed để tạo nguồn
trajectory có gain và kiểm chứng pipeline, chưa phải kết luận về phương pháp quant.

## 1. Kết quả giữ nguyên protocol

| Eval | Trước RL | Step25 | Step50 | Thay đổi cuối |
|---|---:|---:|---:|---:|
| Dev256 | 199/256 = 77,73% | 209/256 = 81,64% | 215/256 = 83,98% | +16 câu / +6,25 điểm % |
| MATH-500 | 324/500 = 64,80% | — | 347/500 = 69,40% | +23 câu / +4,60 điểm % |

Đều greedy, natural EOS, cùng prompt/tokenizer/ceiling3072 và engine. MATH-500
chỉ dùng reporting; không dùng chọn model, data, LR hoặc checkpoint. Chạy tiếp
đến step50 theo kế hoạch cố định, không tune dựa vào kết quả giữa chặng.

So từng câu: dev có {paired['dev']['improved']} câu từ sai→đúng và
{paired['dev']['regressed']} câu đúng→sai; MATH-500 có
{paired['math500']['improved']} sai→đúng và {paired['math500']['regressed']} đúng→sai.
Đây là gain quan sát trên một run; chưa có multiple seeds hoặc kiểm chứng
replay/FP4. Không trình bày như đã tái lập đầy đủ MRPD.

| Eval | Cap-hit trước → cuối | Median response trước → cuối |
|---|---:|---:|
| Dev256 | 1,56% → 1,56% | 402 → 443 token |
| MATH-500 | 1,80% → 1,60% | 463 → 483 token |

## 2. Thiết lập thực chạy

- Full-weight BF16 forward/backward và gradient accumulation; FP32 master
  weights/Adam moments. Không LoRA/QLoRA, không SFT warm-up, không OPD/teacher
  khác, không reference KL, không length reward hoặc process reward.
- G8,8prompt/source batch =64trajectories, update microbatch1, gradient
  checkpointing. Một optimizer update sau khi toàn bộ source batch hoàn tất.
- GRPO group-relative advantage dùng population std +1e-6. Clip0,2; tổng loss
  token chia cho toàn bộ non-padding completion tokens, bao gồm zero-A groups.
  All-zero-A batch sẽ skip optimizer hoàn toàn; run này cả50batch có update.
- AdamW lr1e-6,5actual-update warmup rồi constant; betas(.9,.999),eps1e-8,
  weight_decay0,max_grad_norm1. Không thay optimizer budget giữa chặng.
- Temperature1,top-p1,top-k0: full-vocabulary sampling. EOS được tính là action;
  padding không vào loss. Prompt<=1024,response3072, native context4096,
  không thay RoPE. Seed42; không shuffle manifest hoặc lịch sử replay.
- Generation batch64. Dùng upstream DynamicCache.batch_select_indices để loại
  finished rows; mapping trả về vẫn giữ source-step/group/sample ban đầu.
- Đây là **Transformers/PyTorch collector**, không phải benchmark vLLM hoặc
  native FP4 serving. Không dùng NeMo/ModelOpt cho phase BF16 này.

MATH train fixed1024 + dev256, stratify subject/level1–4 trước rollout đầu.
Thực tế50steps ghé400prompt độc nhất đầu manifest. Exact normalized-question
hash không trùng train/dev/MATH-500; không tuyên bố đã loại near duplicates hoặc
pretraining contamination. Source IDs và manifests đã lưu để audit.

## 3. Nguồn trajectory và logprob

| Chỉ số | Thực đo |
|---|---:|
| Source steps / optimizer updates | 50 / 50 |
| Prompt visits / trajectories | 400 / 3.200 |
| Completion tokens | {summary['completion_tokens']:,} |
| Tokens thuộc trajectory A≠0 | {summary['active_signal_tokens']:,} |
| Correct trajectories | {summary['correct_rollouts']:,}/3.200 |
| Mixed groups | 351/400 = 87,75% |
| 0/8 groups | 23/400 = 5,75% |
| 8/8 groups | 26/400 = 6,50% |
| Cap-hit | 72/3.200 = 2,25% |
| Grad norm range | {summary['gradient_norm_range'][0]:.4f} – {summary['gradient_norm_range'][1]:.4f} |
| Mean abs behavior/train logp mismatch, token-weighted | {summary['mean_abs_logp_mismatch_weighted']:.6f} |
| Initial clipping fraction do mismatch, token-weighted | {weighted_clip*100:.4f}% |

Truncation được lưu riêng; không coi cap-hit là bằng chứng reasoning tự thân sai.
Scalar signed loss không dùng thay cho độ mạnh gradient. Cached batched BF16 và
teacher-forced microbatch BF16 có sai lệch số; lưu cả hai, denominator dùng actual
sampled behavior logp, không thay bằng detached current logp để ép ratio=1.

**Independent full-history audit: PASS.** Kiểm tra SHA256, thứ tự source/group/
sample, fixed prompt cursor, policy version, original population-std advantages,
token/logp/mask alignment, finite nonpositive logp, finish reason và optimizer
skip accounting trên toàn bộ3.200records. Runtime audit cloud cũng PASS.

Mỗi source step lưu behavior Parquet + old-training-logp Parquet FP32, masks,
reward/gold/prediction parse flags, group mean/std/A, raw text, token IDs và
finish reason. Behavior và pre-update training logp được commit **trước optimizer
step**. PENDING là dấu mốc trước update, UPDATED xác nhận đã update; cả hai được
giữ bất biến. Replay chỉ xử lý step có UPDATED và checkpoint/cursor phù hợp.

Python/NumPy/Torch/CUDA/sampler RNG lưu theo step; initial RNG ngay trước
collector là collector_initial_rng.pt. Model/optimizer/master/RNG checkpoints
0/10/25/50 có COMPLETE và file hashes. Checkpoint10/25/50 mỗi bản
21.612.478.242bytes. Checkpoint0 và nguồn HF vẫn được giữ.

Đây là **selected-token logprob**, đủ làm nguồn PG replay theo lịch gốc; không
phải full-vocabulary teacher logits cho forward-KL tùy ý. Replay parity,
correct-only SFT hoặc FP4 recovery **chưa thực nghiệm**.

## 4. Thời gian, bộ nhớ và chi phí

| Hạng mục | Thực đo |
|---|---:|
| a03 wall, gồm load/smoke/train/eval/checkpoint | {report['wall_s']/60:.2f} phút |
| Tổng rollout chính | {summary['rollout_total_s']/60:.2f} phút |
| Tổng update, gồm logp/backward/IO/optimizer | {summary['update_total_s']/60:.2f} phút |
| Tổng verifier source batches | {summary['verifier_total_s']:.2f} giây |
| Median rollout / update | {summary['rollout_median_s']:.2f}s / {summary['update_median_s']:.2f}s |
| Tổng5 eval | {sum(x['wall_s'] for x in ev.values())/60:.2f} phút |
| Checkpoint10/25/50 | {sum(x['checkpoint_s'] for x in checkpoints)/60:.2f} phút |
| Peak allocated / reserved, cumulative high-water | {summary['peak_allocated_gib']:.2f} / {summary['peak_reserved_gib']:.2f} GiB |

Các phase không bao phủ mọi wall time: còn model load, smoke/restore, checkpoint0,
commit/metadata và orchestration. Không suy ra tốc độ replay/FP4 chỉ từ bảng này.

Ledger pippa5 sau lượt chạy ghi **{float(billing['metered_cost_breakdown']['ephemeral_apps']):.4f}USD
ephemeral compute**, gồm GPU/CPU của a01,a02,a03 và CPU preparation; được bù bằng
monthly credit. Billed cash0 không có nghĩa compute không tốn credit. Snapshot
account-level có thể trễ; raw billing JSON được giữ. Volume3.5141USD trong ledger
là số đã có từ trước và được free_storage offset, không cộng thành GPU cost run.
Ngân sách nội bộ24USD/8h; thực chạy dùng một L40S tại mọi thời điểm, không quay
vòng profile hoặc tạo nhiều replica. Container list sau run là **[]**.

Thời gian a03 theo Asia/Bangkok: {fmt(start)} → {fmt(ended)}.

## 5. Provenance và lỗi giữ nguyên

- Main app: ap-Bf0TPDmYJfvY3EGXZBcrtP, taskta-01M8YN0DXQW8J2EECXQFXEVMHR.
- GPU UUID GPU-30313eb8-36e7-c396-52e1-cd0d5479a7bd, L40S, capability8.9.
- Modal immutable imageim-LzqOAAh3huJm5pkifeEHjL; Torch2.6.0+cu124,
  CUDA runtime12.4, driver620.70.06. Full pip freeze và nvidia-smi được giữ.
- Transformers4.51.3,Math-Verify0.9.0,datasets3.5.0,pyarrow19.0.1,accelerate1.6.0.
- Model revision{meta['config']['revision']}.
- Dataset revision{meta['config']['dataset_revision']}.
- MATH500 revision{meta['test_revision']}.
- Actual scientific source commitfe2a741; immutable source ZIP trên cloud
  provenance/a03_code_snapshot.zip, exact-source CPU9tests PASS trước submit.

a01:318,31s, a02:444,45s, đều smoke PASS rồi được dừng ở baseline, **0RLupdates**.
a01 batch16/a02batch64 vẫn tính finished rows; a03 sửa bằng native cache selection.
Raw FAILED/KeyboardInterrupt và log được giữ; DISPOSITION gắn nhãn
SYSTEMS_SUPERSEDED_BEFORE_RL, không đổi thành model failure. Upper cost hai lượt
trước~0,594USD. Không overwrite evidence hoặc retry GPU tự động.

Smoke GPU dùng4completions×128tokens và synthetic alternating advantages chỉ
để thử backward/update. Sau đó xác nhận từng BF16 parameter và mọi RNG stream
được khôi phục đúng checkpoint0; smoke không nằm trong scientific history.

Cuối a03, cloud report đã COMPLETE và audit PASS, nhưng desktop CLI exit1 do
pickle của TorchVersion (torch.__version__) đòi importtorch trên local không cài
Torch. Đã lấy JSON trực tiếp, giữ nguyên raw console và tạo DISPOSITION riêng.
Code sau run sửa return thành đọc persisted JSON, để chỉ trả builtin types;
4local tests và10remote CPU tests PASS. Không load lại hoặc train lại GPU cho
lỗi nhận metadata. Scientific source archive vẫn giữ bản đã thực chạy.

## 6. File để tiếp tục ngày mai

- Báo cáo này: D:/Downloads/qart/SESSION_REPORT.md.
- Trạng thái: D:/Downloads/qart/LIVE_STATE.md.
- Code/config/runbook: D:/Downloads/qart; local Git branchqart-bf16-collector,
  chưa publish GitHub.
- Toàn bộ log/replay data local: D:/Downloads/qart/local_runs/{run_id}/.
  Có metrics.jsonl,metrics.csv,summary.json,history_audit.json,resources.jsonl,
  raw eval outputs, manifests, original probability shards và checkpoint receipts.
  Khoảng26MB trước receipts cuối; **không tải model weights về máy local**.
- Cloud Volumeqart-bf16-20261204:/runs/{run_id}; trained model cuối ở
  /data/runs/{run_id}/checkpoints/step_0050. Weights và full recovery states ở cloud.

**STOP sau collector BF16 đã hoàn tất.** Bước sau chỉ khi tiếp tục thảo luận:
BF16 chronological PG parity và/hoặc correct-only SFT giữ order; FP4-QDQ/STE
sau khi replay BF16 kiểm chứng. Không coi selected-logp replay là DPO, không
tuyên bố native FP4 compute hoặc quant recovery đã đạt.
'''
(ROOT/'SESSION_REPORT.md').write_text(text,encoding='utf-8')
print('report_written',ROOT/'SESSION_REPORT.md')

live = f'''# QART — trạng thái chuẩn để tiếp tục sau compact

Updated2026-12-04 Asia/Bangkok. **COMPLETE; không còn GPU/container chạy.**

## Latest authorized task đã hoàn thành

User: smoke nhẹ rồi train RL BF16 Qwen2.5-Math-1.5B; lưu đủ rollout/logprob và
đúng thứ tự; theo dõi liên tục để tránh treo. Chỉ collector BF16 trong lượt này.
Chưa chạy chronological replay, SFT, PG parity hoặc FP4-QDQ/STE. Không tự mở GPU
hoặc tiếp tục phase khác chỉ vì đọc file này; hôm sau thảo luận thiết kế trước.

## Kết quả chính

- Source/optimizersteps50/50;400promptvisits;3200rollouts;1,878,344completiontokens.
- Dev256:199→209→215correct ở0/25/50 =77.73→81.64→83.98%, gain6.25pp.
- MATH500:324→347/500 =64.8→69.4%, gain23questions/4.6pp.
- PairedMATH500:42sai→đúng,19đúng→sai. Mộtseed, chưa chứng minh phương pháp quant.
- Mixed351/400=87.75%;0/8=23/400;8/8=26/400. Cap-hit72/3200=2.25%.
- GPU peakallocated31.40GiB/reserved35.54GiB. NoNaN/Inf/OOM.
- a03 wall6917.39s=115.29min; rollout3776.59s/update638.13s.
- Billing snapshot CPU/GPU account pippa5:{float(billing['metered_cost_breakdown']['ephemeral_apps']):.4f}USD
  metered (monthlycredit), gồm a01/a02/CPUprep. Snapshot có thể được reconcile;
  giữ raw billing JSON. Không suy billedcash0 thành không tốn credit.

## Runtime và nguồn chuẩn

- ProjectD:/Downloads/qart, localGit branchqart-bf16-collector; chưa publish.
- RunID{run_id}; pippa5/snowleopard132109.
- Appap-Bf0TPDmYJfvY3EGXZBcrtP STOPPED, taskta-01M8YN0DXQW8J2EECXQFXEVMHR.
- GPU UUID GPU-30313eb8-36e7-c396-52e1-cd0d5479a7bd; oneL40S.
- Imageim-LzqOAAh3huJm5pkifeEHjL, torch2.6.0+cu124/transformers4.51.3,
  CUDA12.4/driver620.70.06. Exact packages/nvidia-smi saved.
- NativeBF16 fullweights/gradients with FP32 master/Adam; noadapters/offload/OPD/SFT.
- G8,8prompt/update,64trajectories;response3072/prompt1024/native4096;T1,p1,k0;
  lr1e-6,warmup5,global completion-token mean inclzero-A,clip.2,gradnorm1.
- Source manifest1024train+256dev MATHlevel1–4, fixed once, never reshuffle.
  Math500 reportingonly; model/data exactrevisions in config+metadata.
- Scientific sourcecommitfe2a741, archiveprovenance/a03_code_snapshot.zip;
  9CPUtests PASS before GPU. Postrun JSONreceipt-only fix has10CPUtests PASS.

## Artifacts và replay contract

Cloud Volumeqart-bf16-20261204:/runs/{run_id}.
Final model/data states: /data/runs/{run_id}/checkpoints/step_0050.
Checkpoints0/10/25/50 retained;10/25/50 each21,612,478,242bytes inclmaster/Adam/RNG.
Do not delete training states or transfer/re-download model to local without need.

Local complete historyD:/Downloads/qart/local_runs/{run_id}/ (~26MB):
rollouts/*.behavior.parquet and *.training_logp.parquet, SHA256, PENDING/UPDATED,
originaltokenIDs/masks/R/A/groupstats/behaviorLP/oldtrainingLP/order;metricsJSONL/CSV,
allraw eval outputs,source manifests,resourcesJSONL,report/summary/history_audit.
Weights remaincloud. Runtimehistory audit and independentall3200row audit PASS.
Use UPDATED as authoritative completedupdate; PENDING is retained historical marker.
Replay reads(source_step,group_id,sample_id), no retokenize/renormalize/shuffle.
Selected-tokenlogp isnot fullvocabularyteacher logits; fullKLnot recoverable from
selectedlogp alone. No replay parity/quant recovery claim yet.

## Attempt/error history — preserve labels

a01(318s) and a02(444s):smokePASS,zeroRLsteps,explicitlystoppedsystems attempts;
rawFAILED/KeyboardInterrupt kept with SYSTEMS_SUPERSEDED_BEFORE_RL disposition.
a03 removesEOSrows via upstreamDynamicCache.batch_select_indices; no customCUDA.

a03 finished cloudCOMPLETE+auditPASS but CLIexit1 on returnedTorchVersion subtype
requiringlocaltorch. NoGPUretry. Read persistedJSON to verify allresults, fixed
future return to read_json(report.json); local4tests/remote10testsPASS and readonly
statusRPC exit0. Rawconsole/report preserved, CLIENT_RECEIPT_DISPOSITION separate.

Read SESSION_REPORT.md and RUNBOOK.md; source cfg current. Original oldproject
Qwen3hybrid evidence/PROJECT_STATE.yaml remains untouched and is not this experiment.
'''
(ROOT/'LIVE_STATE.md').write_text(live,encoding='utf-8')

legacy = ROOT.parent/'opd_grpo_frontier_v1_2x3090'/'QART_CURRENT_STATE.md'
if legacy.exists():
    legacy.write_text(f'''# QART — đọc đầu tiên khi tiếp tục / compact

Updated2026-12-04 Asia/Bangkok. **COLLECTOR_COMPLETE_GPU_STOPPED**.

Latest task đã xong: smoke rồi train RL BF16 Qwen2.5-Math-1.5B Base,
lưu đầy đủ rollout/logprob theo chronology và theo dõi đến hoàn tất.

- Project riêng: D:/Downloads/qart. Đọc LIVE_STATE.md và SESSION_REPORT.md ở đó.
- Run{run_id},pippa5/snowleopard132109,1L40S,50/50source+optimizerupdates.
- G8,8prompt/update,response3072/native4096,fullBF16+FP32master/Adam;
  không SFTwarmup/OPD/adapters/KL/lengthreward/shuffle.
- Dev199→209→215/256 ở0/25/50; cuối83.984375%,gain6.25pp.
- MATH500324→347/500 =64.8→69.4%,gain23câu/4.6pp. Mộtseed/pilot.
- 3200rollouts,1,878,344completiontokens,400promptvisits trên fixed1024manifest.
- Mixed351/400=87.75%,cap-hit72/3200=2.25%; noNaN/Inf/OOM.
- Runtime và independent local all-history audit PASS: SHA/order/A/masks/tokenLP.
- Checkpoints0/10/25/50 giữ đầy đủ; weights/optimizerstates ở Modal Volume
  qart-bf16-20261204:/runs/{run_id}; modelcuốiở
  /data/runs/{run_id}/checkpoints/step_0050.
- Toàn bộ smalllogs+history~26MB cũng ở D:/Downloads/qart/local_runs/{run_id}/.
  Không tải model weights về local. MetricsJSONL/CSV,raw eval outputs đầy đủ.
- a03wall115.29min,peakallocated31.40GiB. Billing snapshot current
  ~{float(billing['metered_cost_breakdown']['ephemeral_apps']):.2f}USD computeaccount (credit),
  gồm earlierattempts/CPUprep; rawbilling saved, mayreconcile.
- Appap-Bf0TPDmYJfvY3EGXZBcrtP STOPPED; containerlist[] verified.

a01/a02 là systems attempts0RLupdates, đã giữrawfailure+DISPOSITION. a03cloud
COMPLETE nhưng cuốiCLI lỗi deserializeTorchVersion trênlocalthiếuTorch; lấyJSON
trực tiếp xác nhậnresults, sửa future return thành pureJSON,10CPUtestsPASS,
readonlystatusRPCexit0. Không mởGPUretry, không xóa/đổi rawreport.

**Không có GPU/job còn chạy. Chưa chạy replay hoặc quant.** Hôm sau thảo luận
trước phase2: BF16PGparity/correct-onlychronologicalSFT rồi mới FP4QDQ/STE.
Selected-tokenlogp không phải fullvocabteacherdistribution. Không coi gainRL này
là chứng minh quant/replay hoặc tái lậpMRPD. Không tự bậtGPU chỉ vì đọc file.

Plan reference: docs/qart/QART_ACTIVE_PLAN_20261204.md và SURVEY_20261204.md.
User's D:/Downloads/QART_RESEARCH_PLAN.md chỉ tham khảo. OldQwen3hybrid/v1
PROJECT_STATE.yaml và evidence cũ không bị sửa, không trộn thành resultsQART.
''',encoding='utf-8')
