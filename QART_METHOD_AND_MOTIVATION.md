# QART — motivation và phương pháp hiện tại

**2026-12-05: cơ sở toán đã viết trong [QART_MATHEMATICAL_FOUNDATION.md](QART_MATHEMATICAL_FOUNDATION.md).**
Đọc objective đúng batch normalization, proof replay-KL projection, phân rã
quantized CE, SFT+KL mixture target, điều kiện chuyển sang native/reward, và
sổ claim–assumption–evidence. Không có dominance/convergence theorem cho pilot;
không thêm GPU. Số liệu hiện hành vẫn là avg@4 phía dưới.

**2026-12-05: eval chuẩn avg@4 đã hoàn tất cho14bản, không train lại.**
Xem `AVG4_SESSION_REPORT.md`: full-response/full-reference Math-Verify,
temperature1,4samples/câu, native4k, CC2048. MATH500: RL→PTQ38.25%,
matched BF16-SFT→PTQ40.55%, replay NVFP443.35%, recovery43.40%,
replay+KL44.95%. Không trộn bảng mới với điểm greedy/boxed-only cũ dưới đây.
Replay hơn RL→PTQ5.10điểm và matched SFT→PTQ2.80điểm trong pilot;
chưa phân biệt được từ-gốc với recovery hoặc lợi ích KL trên MATH500.
Chênh lệch độ hụt sau quant vẫn chưa rõ: chưa tách được giảm sai số quant
khỏi cải thiện policy BF16 nền. GPU/CPU đều đã dừng; chưa có lệnh train tiếp.

Ngày: 2026-12-04, Asia/Bangkok. Trạng thái: khung nghiên cứu để thảo luận,
đã cập nhật theo pilot; không phải lệnh chạy GPU. Tài liệu này xác định hướng
chính mới, thay phần trọng tâm phương pháp trong proposal Downloads v0.1.
Các proposal, cấu hình và báo cáo thực nghiệm cũ vẫn được giữ nguyên.

Thảo luận tiếp theo về chọn data QAT công bằng, khởi tạo trước/sau RL và
giữ hành vi: [QART_MINIMAL_CONTROLS_AND_THEORY.md](QART_MINIMAL_CONTROLS_AND_THEORY.md).
Đối chứng rẻ nhất cho giả thuyết relearn-vs-recovery là cho QAT từ finalBF16
được dùng chính H+ của ta; không cố làm baseline yếu bằng data trái domain.

**Đối chứng này đã chạy xong:** xem `RECOVERY_SESSION_REPORT.md` và
`RECOVERY_LIVE_STATE.md`. Cùng H+, thứ tự và 50 step: từ gốc đạt
Dev 201/256, MATH500 326/500; hậu RL đạt 208/256, 321/500.
Chưa có bằng chứng từ gốc hơn hậu RL (MATH500 ghép cặp p=0,688;
99/500 câu khác đúng/sai). Full-vocabulary KL hiện là HF/QDQ trên
32 Dev prompt × 8 vị trí; chưa phải full native vLLM KL. Không lấy
điểm toán hoặc top1 gần nhau làm bằng chứng giữ nguyên mọi hành vi.
GPU đã tắt. Chưa tự chạy đối chứng dữ liệu tĩnh/curriculum/PG/QAD mới.

**Mới nhất: SFT + KL với teacher BF16 cuối đã train/eval xong.**
Xem `KL_REPLAY_SESSION_REPORT.md`. Giữ nguyên C0/data/order/50step,
thêm KL coefficient1/T1: native NVFP4 đạt Dev207/256, MATH331/500,
so với SFT201/256,326/500. BF16-off357/500 so với347/500.
Heldout HF/QDQ KL tăng0.015635→0.018370; chưa đạt mục tiêu fidelity.
MATH ghép cặp p0.685; không khẳng định ưu thế từ một seed.
Lượt resume chỉ eval (optimizer update0), GPU đã tắt. Không tự mở
lambda sweep, GRPO hoặc moving-teacher từ các gợi ý thảo luận.

### Trọng tâm được làm rõ sau khi đọc lại thảo luận cũ

User nhấn mạnh chỉ cần một hướng chính ở giai đoạn đầu: **tận dụng kinh nghiệm
đã sinh ra khi model học BF16, cho learner học lại dưới QDQ 4-bit để giữ năng
lực tốt hơn khi triển khai precision thấp**. Curriculum chỉ là phần bổ sung
nếu có lợi, không phải điều kiện để hướng chính có giá trị. Không buộc dùng
GRPO replay, KL, hoặc chứng minh đồng thời mọi giả thuyết trong proposal cũ.

Phương pháp tối giản hiện tại là reward-filtered SFT với quantized forward.
Pilot đã có tín hiệu matched-runtime: BF16347/500 ở cả hai learner, NVFP4326
so với294/500. Giá trị riêng của nguồn trajectory RL so với dữ liệu QAT khác
chưa được cô lập; đó là một câu hỏi đối chứng cần ghi nhớ khi nâng claim,
không phải lý do mở tất cả nhánh nghiên cứu cùng lúc.

Các mục7–8 dưới đây là danh sách tùy chọn đã từng đề xuất, không phải hàng đợi
bắt buộc hay điều kiện tất cả phải PASS. Thảo luận chỉ chọn từng bước phục vụ
câu hỏi chính. Không tự launch GPU hoặc đổi objective vì đọc proposal cũ.

## 1. Câu hỏi nghiên cứu

> Có thể tái sử dụng trajectory đã thu được trong quá trình post-training BF16
> để học một checkpoint thích nghi tốt với precision thấp, giữ năng lực tác vụ
> và giảm chi phí thích nghi bổ sung, thay vì phải thu thập lại kinh nghiệm?

Trọng tâm là **giá trị sử dụng lại của kinh nghiệm BF16 trong bài toán thích
nghi precision**. Curriculum, chronological order, policy-gradient replay và
teacher KL là các lựa chọn có thể khảo sát; không phải điều kiện định nghĩa
thành công của hướng nghiên cứu. Pilot vẫn giữ nguyên thứ tự để bảo toàn đối
chứng; tài liệu này không tự cho phép shuffle hoặc đổi objective trong run.

Tên làm việc vẫn là QART. Không tuyên bố phát minh QAT/STE/reward-filtered SFT
hoặc là phương pháp đầu tiên trước khi có novelty audit đầy đủ.

## 2. Motivation

Một lần BF16 RL tạo ra cả final checkpoint và lịch sử: prompt, response,
reward, sampled-token logprob, group/source-step và thứ tự. Khi sản phẩm cần
bản precision thấp, chỉ quant final checkpoint có thể mất chất lượng.

QAT/QAD và online quant-aware RL là những hướng phục hồi đã có. Câu hỏi của
ta là liệu lịch sử đã trả chi phí khám phá có thể làm nguồn supervision hữu
ích cho bước thích nghi quantization, mà không cần training rollout mới.
Không giả định mọi QAT/QAD đều cần sinh dữ liệu mới: nhiều phương pháp cũng
dùng dữ liệu có sẵn; đó là đối chứng trực tiếp, không được bỏ qua.

Ta muốn tận dụng supervision đã có để học năng lực dưới các ràng buộc số học
của precision đích. Đây là một phương pháp training thích nghi quantization,
không phải PTQ thuần và không phải training miễn phí. Giữ điểm BF16 khi tắt
QDQ là một mục tiêu/guardrail đáng kiểm tra, không phải hệ quả được đảm bảo.

Khi BF16 RL đã cần cho sản phẩm, chi phí thích nghi biên gồm chuẩn bị log,
calibration, training learner và export. Nếu phải chạy RL chỉ để tạo log,
chi phí ấy phải tính vào tổng. Evaluation cần generation riêng cho mọi nhánh.
Không gọi toàn pipeline teacher-free: supervision bắt nguồn từ BF16 policy;
pilot chỉ không truy vấn teacher mới trong các update SFT.

## 3. Phương pháp tối giản đã triển khai

Ký hiệu theta0 là checkpoint trước RL; thetaT là final BF16 RL; H là lịch sử
RL; phi là các tham số của learner. Cùng kiến trúc/số tham số trong pilot;
compression đến từ precision, không đến từ giảm số tham số.

```mermaid
flowchart LR
  A[Checkpoint gốc theta0] --> B[BF16 RL]
  B --> C[Final BF16 thetaT]
  B --> H[Log trajectory H và reward]
  H --> D[Chọn trajectory reward đúng]
  A --> E[Learner từ theta0]
  D --> E
  E --> F[SFT với QDQ precision đích]
  F --> G[Tham số học được phi và quantizer state]
  G --> I[QDQ off: BF16]
  G --> J[Packed low-bit: cùng quantizer đích]
```

1. Thu thập H trong BF16 RL, giữ provenance và membership train/eval.
2. Chọn response có reward verifier=1. Đây là nhãn outcome; không mặc định
   từng bước reasoning trong response đều đúng.
3. Khởi tạo learner từ theta0, fresh optimizer. Đó là init của pilot hiện tại;
   init từ final thetaT cũng là đối chứng hợp lệ, không được cấm để cứu method.
4. Tối ưu completion-only NLL, forward có QDQ weight+activation theo precision
   đích. Có thể viết loss cho mỗi batch là:

   L = -sum[i,t](1[Ri=1] * mit * log pi_Q(phi)(yit | xi, yi,<t))
       / sum[i,t](1[Ri=1] * mit).

5. Pilot dùng ModelOpt vendor STE, BF16 parameters/GEMM và FP32 master/Adam.
   Không cập nhật trực tiếp packed FP4 và không gọi đây là native FP4 training.
6. Đo phi khi bỏ QDQ và bản packed low-bit khi bật đúng quantization đích,
   bằng generation thực của student, không dùng NLL teacher-forced thay accuracy.

Loss hiện tại không dùng importance ratio, group advantage, KL hay behavior
logprob làm trọng số. Các logprob đã lưu phục vụ audit và extension có thể
nghiên cứu sau. Không gọi pilot là offline GRPO/DPO hoặc full-distribution KD.

Setting đã chạy: Qwen2.5-Math-1.5B, 1845 positive trajectories/377 unique prompts,
868424 completion tokens, 50 update theo source boundaries, không shuffle,
LR1e-6/warmup5/micro1/full weights. Cùng default/max NVFP4 W4A4 recipe,
128 calibration records/78591 tokens train-only; global calibration frozen
sau init, vendor dynamic block scaling còn hoạt động; không học scale.
Embedding/lm_head nằm ngoài phần quantized, KV BF16. Packed inference là native
CUTLASS trên B200 qua stockvLLM0.33. Không suy diễn tương đương W4A16/Hopper.

## 4. Bằng chứng hiện có và giới hạn của nó

Đối chứng runtime đã đồng bộ: Torch2.14/HF5.20/B200 class, cùng training helper,
data/order/hyperparameters; inference stockvLLM0.33/CC500/greedy/naturalEOS,
Dev256 và MATH500. Hai run có GPU UUID khác nhau, cùng class.

| Learner / deployment | Dev đúng/256 | MATH500 đúng/500 |
|---|---:|---:|
| BF16-SFT / BF16 | 216 (84.38%) | 347 (69.4%) |
| BF16-SFT / PTQ NVFP4 | 187 (73.05%) | 294 (58.8%) |
| QAT-SFT / BF16, QDQ off | 221 (86.33%) | 347 (69.4%) |
| QAT-SFT / packed NVFP4 | 201 (78.52%) | 326 (65.2%) |

MATH500 low-bit gain32câu/6.4pp; quantization gap53→21câu (10.6→4.2pp).
Hai checkpoint BF16 có cùng aggregate accuracy, không có nghĩa cùng hành vi.
Original C0 và final RL BF16 lần lượt317/500 và347/500; pilot gợi ý truyền được
năng lực đã học qua các response đúng vào learner cùng kiến trúc.

Kết luận được hỗ trợ: với một lịch sử RL/seed và recipe NVFP4 max này, dùng QDQ
trong khi học lại các trajectory đúng tạo low-bit deployment tốt hơn BF16-SFT
rồi PTQ; BF16-off quality không giảm trên MATH500 ở pilot. Đây chưa phải bằng
chứng vượt mọi PTQ, hơn QAD tốt nhất, giữ nguyên hành vi, hoặc mở rộng được
sang model lớn/2bit. Báo cáo raw/cost: MATCHED_RUNTIME_SESSION_REPORT.md.

Quan trọng: QAT packed hiện dùng chính quantizer/calibration state đã tham gia
training. Chưa thử lấy clean BF16 phi rồi PTQ độc lập với calibration mới;
chưa chứng minh robustness với bất kỳ PTQ/precision nào. Không gộp hai claim.

## 5. Vị trí so với nghiên cứu đã có

Scan giới hạn nguồn primary ngày2026-12-04, không phải systematic novelty proof.

| Nguồn | Điều liên quan đã có | Câu hỏi cần kiểm chứng của ta |
|---|---|---|
| [MRPD v2, Sec3.3/4.4](https://arxiv.org/html/2611.24059v2) | Dùng lại log RL để consolidate expert; có cả baseline SFT và chỉ dùng reward1 | Dùng log làm supervision thích nghi precision; định lượng lợi ích và chi phí trong quant |
| [NVIDIA QAD](https://arxiv.org/abs/2601.20088) | Distill full-precision teacher vào model quant với KL để phục hồi NVFP4 | So với cách dùng trajectory sẵn có, không thêm teacher query trong hard-target SFT |
| [Reasoning-QAT](https://arxiv.org/abs/2601.14888) | QAT cho reasoning, KD/PTQ-init/RL và calibration domain | Không coi QAT reasoning là novelty; kiểm tra vai trò nguồn trajectory và chi phí |
| [NeMo QARL](https://docs.nvidia.com/nemo/rl/latest/guides/quantization-aware-rl.html) | Quant-aware train/generation GRPO và distillation | Đối chiếu với thích nghi có online rollout, cùng quality target/compute |
| [Train Where the Quantized Model Goes](https://arxiv.org/abs/2609.26708) | OPD trên prefix do model quant tự sinh để xử lý mismatch | Kiểm tra giới hạn coverage của lịch sử BF16; không hứa offline logs đủ ở mọi bit |

Đóng góp tiềm năng phải nằm ở bằng chứng/recipe có giá trị cho **tái sử dụng
kinh nghiệm qua precision**, không chỉ ghép QAT và SFT. Nếu final-init QAT/QAD
trên cùng log làm tốt hơn, phải báo và dùng nó để chọn phương pháp thực tế.
Nếu dữ liệu teacher final mới sinh rẻ hơn/tốt hơn thì cũng phải phản ánh.

## 6. Ba giả thuyết, không ràng buộc curriculum

- H1: Lịch sử BF16 RL là supervision đủ hữu ích để tạo learner low-bit chất
  lượng tốt. Pilot hỗ trợ feasibility; chưa cô lập giá trị riêng của nguồn log.
- H2: Cho quantization tham gia lúc học trajectory làm giảm loss chất lượng
  triển khai so với BF16-SFT→PTQ, trong khi giữ high-precision quality. Có một
  pilot matched-runtime dương; cần replication và baseline mạnh hơn.
- H3: Tái dùng kinh nghiệm đạt tradeoff chất lượng/chi phí thích nghi tốt hơn
  thu thập online mới hoặc QAD chuẩn trong một số setting. Chưa được đo.

Order/chronology là ablation thứ cấp. PG/KL, learned scales, mixed BF16/low-bit
forward, nhiều quantizer và online polish chỉ thêm khi xác định được thiếu sót
cụ thể. Không tăng độ phức tạp chỉ để làm phương pháp trông mới.

## 7. Các kiểm chứng có thể chọn sau — không bắt buộc làm hết

1. **Re-PTQ độc lập clean BF16 phi của QAT**, cùng recipe/data128 và fresh
   calibration, eval tương tự. Không train thêm. So với packedQAT326/500 và
   matched-SFT→PTQ294/500. Tách quantizer-state coupling khỏi weight robustness.
2. **Post-hoc recovery baseline mạnh:** từ final GRPO thetaT, học QAT-SFT trên
   chính dữ liệu lịch sử, matched runtime/token/update budget; sau đó QAD chuẩn
   nếu cần. Không ép baseline bắt đầu C0 nếu init chuẩn mạnh hơn.
3. **Giá trị nguồn dữ liệu:** so cùng QAT objective trên log đúng với response
   đúng do final teacher sinh mới, cùng prompt pool và matched training token/
   optimizer budget. Tính thêm chi phí generation/verifier/teacher của baseline.
   Nếu ngang chất lượng nhưng log rẻ hơn, efficiency vẫn là kết quả hữu ích.
4. Khi trên đã rõ, replicate bằng các **lịch sử RL độc lập**, rồi một model/
   precision thứ hai có runtime được hỗ trợ. Fixed C0/no dropout/order khiến
   chỉ đổi learner seed trên cùng log có thể không tạo replication thực chất.
   Chia sẻ cùng history/quant recipe giữa mọi nhánh của mỗi source seed.

MATH500 đã xem qua các pilot: không dùng để tune/selection recipe tiếp theo;
giữ dev train-disjoint để quyết định và thêm kiểm tra heldout chưa dùng cho
thiết kế nếu mở confirmatory study. Không biến pilot thành preregistered test.

## 8. Experiment card cho bước rẻ nhất — đề xuất, chưa launch

- Question: weight BF16 đã học với QDQ còn giữ lợi ích khi PTQ lại độc lập?
- Variant: chỉ thay quantizer state bằng fresh PTQ; cùng learned phi.
- References: saved packedQAT326/500; matched BF16-SFT→PTQ294/500, cùng controls.
- Primary: full MATH500 greedy correct/500; Dev256 và cap/format là guardrails.
- Success scope: pilot này trả lời robustness với đúng recipe, không tất cả PTQ.
  Đề xuất ngưỡng thực dụng trước launch: gần savedQAT trong1pp và hơn baseline;
  đây là gợi ý mới, chưa phải tiêu chí đã đăng ký hoặc inference thống kê.
- Seed: cùng checkpoint hiện có để cô lập fresh calibration; không gọi là seed2.
- Budget: lượt hiện tại0GPU; chưa chốt cap GPU cho next run. Phải ghi run card
  trước một execution identity mới; không chạy vì đọc tài liệu này.
- Cheapest gate: CPU check clean phi/source SHAs và exact calib/eval settings,
  sau đó một quant+native vLLM eval có bound, cleanup và shutdown proof.

## 9. Chi phí và tiêu chí báo cáo

C_total = C_BF16_RL + C_prepare_history + C_adaptation + C_calib_export.
C_marginal_given_RL = C_prepare_history + C_adaptation + C_calib_export.
Teacher-logit scoring được cộng nếu dùng KD; fresh generation/verifier cộng
khi dùng online/new-data baseline. Log evaluation và engineering overhead riêng.

PTQ là mốc không-gradient rẻ; QAT cần thêm training. So cost-to-quality/Pareto,
không chỉ cùng số update hoặc accuracy. Timing pilot hiện tại: QAT update522.33s
và matched BF16-SFT update219.53s trên B200; QAT có overhead thực. Tổng wall job
20.66min và10.25min gồm những control/eval khác nhau, không dùng trực tiếp làm
speedup thuật toán. Chưa đo online QARL để kết luận tiết kiệm bao nhiêu lần.

Theo dõi low-bit quality, BF16-off quality, quantization gap, paired flips,
format/cap/length, teacher-forced logits/top-k trên fixed prefixes nếu làm
mechanistic study, training/generation/scoring/I/O cost, deployment backend.
Accuracy equal không đảm bảo tương đồng phân phối hoặc an toàn ngoài math.

## 10. Nguyên tắc không để lệch hướng

Core hiện tại: reuse BF16 trajectories + quant-aware learner + deployed quality
và chi phí. Giữ implementation tối giản nếu nó đủ tốt. Không bắt PG/chronology
phải thắng. Không đổi quantizer làm PTQ yếu đi. Không bỏ baseline QAT/QAD mạnh.
Không gọi trọng số số thực học bằng QDQ là model được train native FP4.
Không tự chuyển sang viết kernel, MoE120B, nhiều dataset hoặc ma trận hàng chục
thí nghiệm trước khi câu hỏi giá trị nguồn log và baseline recovery được trả lời.

Không có GPU work được launch trong lượt cập nhật motivation/phương pháp này.
