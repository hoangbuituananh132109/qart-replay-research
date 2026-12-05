# QART — motivation và phương pháp chính cho paper

Cập nhật 2026-12-05, Asia/Bangkok. Đây là bản framing hiện hành, thay nội dung thảo luận/phương án cũ trong file này. Lịch sử trước sửa nằm ở Git commit `129303c`; các báo cáo và raw evidence không thay đổi. **Không chạy thêm GPU hoặc sửa code training.**

Bản tiếng Anh có thể đưa vào paper: [paper/QART_MOTIVATION_AND_METHOD.md](paper/QART_MOTIVATION_AND_METHOD.md). Chứng minh và giả định: [QART_MATHEMATICAL_FOUNDATION.md](QART_MATHEMATICAL_FOUNDATION.md). Số liệu chuẩn hiện tại: [AVG4_SESSION_REPORT.md](AVG4_SESSION_REPORT.md).

## 1. Câu hỏi chính và phát biểu một câu

> **Có thể dùng lại trajectory đã sinh trong quá trình RL BF16 để học một bản triển khai low-bit có chất lượng tốt hơn không?**

QART dùng các trajectory được verifier chấp nhận làm supervision, cho learner học qua forward quantized, rồi export và đánh giá bản low-bit bằng native serving. Giá trị muốn nghiên cứu là **tái sử dụng kinh nghiệm RL để thích nghi precision**. Curriculum và teacher-KL là phần mở rộng; khởi tạo từ trước RL là lựa chọn pilot, chưa phải điều kiện để ý tưởng reuse có giá trị.

Tên làm việc vẫn là QART. Chưa chốt acronym expansion hoặc tuyên bố firstness. Không gọi objective hiện tại là replay GRPO: code đang dùng SFT completion-only dưới QDQ/STE.

## 2. Motivation — bản viết cho thảo luận paper

Một lượt RL BF16 tạo ra hai tài sản: checkpoint cuối và lịch sử kinh nghiệm đã thu thập. Lịch sử gồm prompt, response, reward và provenance của policy tại lúc sinh. Khi cần một bản model precision thấp để triển khai, ta có thể tiếp tục khai thác kinh nghiệm ấy thay vì chỉ sử dụng trọng số cuối. Câu hỏi là liệu các hành vi đã được chấp nhận trong quá trình học có thể làm supervision cho bước thích nghi quantization hay không.

PTQ, QAT và QAD là những cách triển khai/thích nghi đã có. QAT/QAD có thể dùng dữ liệu sẵn có, nên không được tạo motivation bằng giả định rằng mọi phương pháp phục hồi đều phải sinh dữ liệu mới. Ta tập trung vào một nguồn dữ liệu cụ thể: **trajectory đã trả chi phí khám phá trong chính quá trình RL BF16**. Dùng lại log RL cho consolidation đã có tiền lệ; câu hỏi ở đây là giá trị của kinh nghiệm ấy khi learner phải hoạt động dưới ràng buộc precision khác.

Phương pháp cốt lõi cho learner học các completion được chấp nhận, trong lúc forward đã có quantization weight/activation đích. Như vậy objective học hành vi tác vụ có tiếp xúc với tác động số học của quant. Ta kỳ vọng tìm được tham số hữu ích cho bản low-bit, thay vì coi độ gần trọng số BF16 là đủ để quyết định chất lượng. Đây là cơ chế và giả thuyết hợp lý; không phải chứng minh optimizer chắc chắn bù được sai số.

Trong hard-target replay, không cần training rollout mới hoặc truy vấn phân phối teacher mới. Vẫn phải trả chi phí chuẩn bị log, calibration, train learner và export. Nếu RL BF16 vốn đã cần cho sản phẩm, log là tài sản có sẵn; nếu chạy RL chỉ để tạo dataset quant thì phải cộng toàn bộ chi phí RL. Evaluation vẫn có generation riêng. Hiệu quả kinh tế là câu hỏi thực nghiệm, chưa thể suy ra chỉ từ việc reuse.

Tiêu chí chính là **chất lượng bản quant khi native serving**, với BF16-shadow quality và quantization gap là diagnostics. Ta không cần chứng minh chronology là curriculum tốt hoặc student quay lại đúng parameter path của GRPO để đặt câu hỏi này.

## 3. Phương pháp chính

```mermaid
flowchart LR
    A[Checkpoint trước RL] --> B[RL BF16]
    B --> C[Checkpoint cuối BF16]
    B --> H[Lịch sử prompt / response / reward]
    H --> P[Chọn trajectory verifier chấp nhận]
    A --> L[Learner + quantization đích]
    P --> L
    L --> S[Replay SFT qua QDQ / STE]
    S --> W[Shadow weights và quantizer state]
    W --> N[Export low-bit và native serving]
```

### 3.1. Dữ liệu và initialization

Gọi checkpoint trước/sau RL là \(\theta_0,\theta_T\); lịch sử là \(\mathcal H\). Chọn \(\mathcal H^+=\{i:r_i=1\}\), giữ token IDs, completion masks, source/group/sample IDs và termination thực đã quan sát. Reward một nghĩa là verifier chấp nhận outcome, không chứng nhận mọi bước reasoning đúng. Capped response không được tự thêm EOS.

Primary pilot khởi tạo learner \(\phi\leftarrow\theta_0\), cùng kiến trúc/số tham số, fresh optimizer. Khởi tạo từ \(\theta_T\) là recovery variant hợp lệ dùng cùng nguồn log. Không biến việc bắt đầu từ gốc thành giả định rằng nó phải tốt hơn recovery.

### 3.2. Objective tối giản

Với mỗi batch accepted không rỗng, đặt \(N_k=\sum_{i\in\mathcal H_k^+}\sum_t m_{it}\). Loss là

\[
\mathcal L_k(\phi;c)=-\frac{1}{N_k}
\sum_{i\in\mathcal H_k^+}\sum_t m_{it}
\log Q^D_{\phi,c}(y_{it}\mid x_i,y_{i,<t}).
\]

\(Q^D\) là forward QDQ của learner; \(c\) chứa numeric scales, exclusions, layout và scaling rules. Tất cả microbatch trong một optimizer step dùng cùng mẫu số \(N_k\); prompt không là target. Một batch nguồn tạo một update. Khi batch lengths khác nhau, batch-average không bằng global token-average trên toàn log.

Training dùng shadow parameters BF16, FP32 master/Adam và vendor STE. Frozen global calibration buffers vẫn đi cùng dynamic block scaling của vendor. Không cập nhật trực tiếp packed FP4. Export giữ state đích đã tham gia adaptation; fresh re-PTQ với calibration mới là pipeline khác.

Core loss không dùng behavior logprob, group advantage, importance ratio hay teacher KL. Logprob được lưu để audit; training hiện tại không phải offline GRPO/DPO hoặc full-distribution distillation. QAT/STE là machinery đã có; nguồn supervision lịch sử và hiệu quả thích nghi precision là trọng tâm nghiên cứu.

### 3.3. Thứ tự là implementation đã giữ, không phải contribution bắt buộc

Pilot giữ source-batch membership và source/group/sample order, một pass, không shuffle/packing. Điều này giữ đối chứng và provenance. Một fixed schedule khác vẫn có thể định nghĩa cùng hướng reuse; lợi ích riêng của chronological curriculum chưa được đo. Văn bản này không đổi schedule hiện tại hoặc cho phép chạy ablation mới.

### 3.4. Đầu ra và tiêu chí

Đầu ra là learned shadow weights \(\phi\), quantizer state \(c\), packed low-bit checkpoint và evidence của native generation. Bản BF16/QDQ-off dùng để đọc chất lượng nền; QDQ teacher-forced loss dùng để đọc objective. Không thay native accuracy bằng NLL hoặc kết quả chỉ load được model. Exclusions/mixed precision phải được ghi đúng theo recipe và actual runtime.

## 4. Phần toán đưa vào phương pháp

Với trọng số token đúng theo batch normalization, objective ở một \(\phi\) cố định có dạng

\[
F_D=\mathbb E_{h\sim d_{\mathcal H}}
[H(\nu_{\mathcal H}(\cdot\mid h))+
D_{KL}(\nu_{\mathcal H}(\cdot\mid h)\|Q^D_{\phi,c}(\cdot\mid h))].
\]

Đây là phép khớp phân phối hành động accepted trong lịch sử qua quantized forward. Nó không tự bằng phân phối teacher cuối và không tái hiện GRPO gradient. Identity không cần log i.i.d.; generalization sang prefix/test mới cần giả định khác.

Tại cùng prefix/shadow weights, logits BF16 là \(z\), QDQ là \(z+e\), xác suất tương ứng \(p,q\), target \(\nu\):

\[
\operatorname{CE}(\nu,q)-\operatorname{CE}(\nu,p)
=(p-\nu)^\top e+D_{KL}(p\|q).
\]

Đẳng thức cho thấy task loss dưới quant gồm tương tác với perturbation. Đây là rationale để train qua quantized forward. Nó không bảo đảm giảm weight-MSE/KL, hội tụ STE/Adam hoặc giữ nguyên toàn bộ behavior. Các bound success/coverage chỉ để giải thích điều kiện cần cho tuyên bố mạnh hơn; chưa dùng chúng làm chứng nhận từ số đo pilot.

## 5. Phần mở rộng

| Phần | Vai trò | Trạng thái |
|---|---|---|
| Curriculum/chronological scheduling | Cách sắp lịch sử để có thể hỗ trợ optimization | Chronology đang được giữ; chưa có so sánh shuffle; không phải điều kiện core |
| Final-teacher KL | Thêm soft supervision từ \(P_T\) trên cùng logged prefixes | Đã có pilot; không đưa vào định nghĩa core hoặc dùng làm headline thay core |
| Khởi tạo từ final RL | Recovery variant trên cùng nguồn trajectory | Đã có control; chưa thấy from-origin tốt hơn |

Nếu thêm KL:

\[
\mathcal L_k^{+KL}=\mathcal L_k+
\frac{\lambda}{N_k}\sum_{i,t}m_{it}
D_{KL}(P_T(\cdot\mid h_{it})\|Q^D_{\phi,c}(\cdot\mid h_{it})).
\]

Core đặt \(\lambda=0\). Với KL, teacher frozen và thêm chi phí teacher scoring. Target lý tưởng pha trộn \((\nu_{\mathcal H}+\lambda P_T)/(1+\lambda)\), không bắt buộc bằng teacher. Không kỳ vọng mọi train/heldout/native KL đều giảm đơn điệu.

## 6. Evidence được dùng trong paper hiện tại

Một source RL seed, Qwen2.5-Math-1.5B, 50 GRPO steps/G8. Replay 1.845 accepted records/377 prompt, 868.424 completion tokens/50 updates, train-only calibration 128 records. NVFP4 ModelOpt0.48; native stock vLLM0.33/CUTLASS trên B200. Pilot là mixed recipe, không đồng nhất mọi tensor đều bốn bit. Chưa suy ra kết quả cho Hopper/kernel khác.

Eval chuẩn: Dev256 và MATH500, mỗi câu bốn sample, temperature1, context4k, full-reference/full-response Math-Verify. Avg@4 là trung bình sampled pass@1, không phải pass@4. Không trộn với greedy/boxed-only cũ.

| Pipeline | Dev avg@4 | MATH500 avg@4 |
|---|---:|---:|
| Final RL BF16 | 62.99% | 47.90% |
| Final RL → PTQ NVFP4 | 51.86% | 38.25% |
| Matched BF16 replay-SFT → PTQ | 55.18% | 40.55% |
| **Core replay QAT / QART, native NVFP4** | **55.66%** | **43.35%** |
| Final-init replay recovery QAT | 56.84% | 43.40% |

Headline core: **+2,80 điểm % MATH500** so matched BF16 replay-SFT→PTQ; paired prompt-bootstrap95% [+0,45;+5,20]. So final RL→PTQ là +5,10 điểm [+2,70;+7,55]. Đây là tín hiệu deployment trong pilot, không phải ưu thế mọi dataset/bitwidth hoặc proof nguồn log luôn tốt hơn dữ liệu khác.

Core so recovery là −0,05 điểm [−2,40;+2,35]; chưa có ưu thế từ-gốc. Numeric calibration của hai init khác nhau nên control còn gồm calibration đi kèm. Bản thêm KL đạt44,95% MATH500, nhưng gain +1,60 điểm có CI chứa0; giữ nó ở mục extension.

Điểm native +2,80 phân rã thành BF16-shadow +2,25 và accuracy-gap sau quant giảm +0,55. CI của giảm gap là [−2,40;+3,55]. Vì vậy **chưa cô lập việc giảm riêng sai số quantization** khỏi policy BF16 nền tốt hơn. Cũng chưa chứng minh giữ nguyên behavior, hội tụ, curriculum hoặc cost dominance.

Matched control dùng chính log \(\mathcal H^+\): nó kiểm tra tác động của quant-aware forward trên nguồn supervision này. Giá trị riêng của việc chọn RL-history so với một data QAT khác chưa được cô lập. Ghi rõ điều này là đủ cho claim pilot; không tự mở ma trận thí nghiệm vì tài liệu này.

## 7. Cách phát biểu contribution

1. Đặt bài toán và triển khai việc tái sử dụng trajectory accepted của RL BF16 cho quantization-aware adaptation, không cần training rollout/teacher-distribution query mới ở hard-target core.
2. Mô tả chính xác objective đang khớp phân phối nào và tác động quant đi vào task loss như thế nào; ghi rõ giả định cho các tuyên bố fidelity mạnh hơn.
3. Cung cấp pilot native serving cho thấy bản low-bit hữu ích và hơn matched BF16 replay-SFT→PTQ trong setting đã đo; báo cả recovery và các giới hạn.

Không gọi các identity cổ điển là theorem mới, không coi ghép SFT/STE là novelty đã xác lập, không claim hơn QAT/QAD tốt nhất. Điểm nghiên cứu cần phát triển là cách dùng kinh nghiệm đã có để tạo low-bit policy tốt trong điều kiện triển khai thực.

## 8. Nguồn và ranh giới công việc

- [Replay, Don't Resample v2](https://arxiv.org/abs/2611.24059v2): tiền lệ reuse log RL cho consolidation; không mượn kết luận curriculum của họ làm bằng chứng cho ta.
- [NVIDIA QAD v3](https://arxiv.org/abs/2601.20088v3) và [ModelOpt QAT/QAD guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html): machinery/teacher distillation đã có. Đã kiểm tra primary sources ngày2026-12-05; không phải systematic novelty audit.
- Báo cáo greedy cũ, các proposal/experiment card trước và mọi raw result được giữ trong Git/báo cáo riêng. Không dùng threshold hoặc đề xuất cũ như lệnh đang được authorize.
- Lượt này chỉ sửa prose và một lỗi gõ LaTeX trong tài liệu toán. Không train/eval mới, không tải model, không đổi objective/calibration/schedule/serving config, không gọi Modal hoặc bật GPU.
