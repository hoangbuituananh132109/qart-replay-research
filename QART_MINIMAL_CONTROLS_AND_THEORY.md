# QART — dữ liệu đối chứng, initialization và giữ hành vi

2026-12-04, Asia/Bangkok. Thảo luận thiết kế; không launch GPU hoặc đổi loss.
Đọc cùng QART_METHOD_AND_MOTIVATION.md. Chỉ chọn từng câu hỏi, không bắt buộc
làm toàn bộ các đối chứng dưới đây trong một lượt.

## 1. Câu hỏi user muốn làm rõ

QART từ checkpoint trước RL có thể học lại năng lực qua lịch sử BF16 dưới QDQ
và tìm nghiệm tốt hơn cách QAT sửa final checkpoint không? Đồng thời, QAT/QAD
có thể đổi hành vi dù giữ benchmark accuracy; cách của ta có tránh được không?

Đây là hai vấn đề: tối ưu hữu hạn-budget và fidelity với final BF16 policy.
Không có chứng minh hiện tại rằng khởi tạo theta0 luôn tốt hơn thetaT, rằng
offline replay tái tạo chính xác teacher, hoặc QAD vốn không nhắm BF16.

## 2. Bài toán chung và giới hạn của lập luận tối ưu

Gọi theta0 là pre-RL checkpoint, thetaT là final BF16 RL, H+ là đúng tập1845
trajectories đã dùng. Q bao gồm weight/activation quantization và state cần
thiết; với mỗi batch, loss completion-only token-normalized là

L_Q(w;H+) = -sum[i,t] mit log pi_Q(w)(yit|xi,yi,<t) / sum[i,t] mit.

QART-SFT: w_init=theta0, học trên H+ với QDQ và vendor STE.
Recovery-QAT-SFT: w_init=thetaT, học trên chính H+ với QDQ và vendor STE.

Nếu cùng quantizer state, dữ liệu, constraints và loss, hai nhánh có cùng
bài toán tối ưu toàn cục. Initialization không đổi infimum của loss. Nếu một
nhánh đã đạt global minimum thì nhánh kia không thể có loss nhỏ hơn global
minimum đó. Vì vậy không tồn tại kết luận strict dominance chỉ từ việc đi từ
gốc thay vì cuối; lợi ích có thể nằm ở basin, đường đi hoặc finite-step budget.
Training loss nhỏ hơn cũng chưa đảm bảo heldout task accuracy lớn hơn.

Nếu calibration thực hiện riêng ở mỗi init, quantizer state có thể khác. Một
comparison thực dụng nên cho mỗi pipeline calibration chuẩn từ đúng init,
cùng recipe/data128/budget, lưu scales; đó là comparison initialization strategy
và calibration đi kèm, không phải chứng minh riêng weight initialization.
Muốn cô lập riêng weights với chung numeric scales cần cặp run được thiết kế
riêng; không ép baseline dùng calibration không phù hợp rồi claim chiến thắng.

Theo cùng thứ tự trajectory không có nghĩa theo cùng gradient RL: SFT lọc đúng
khác GRPO dùng group advantages/negative examples/behavior ratios. Kể cả khi
bỏ quant, SFT không có ràng buộc phải trở lại thetaT hoặc đúng policy thetaT.

Với một replay dùng đúng objective g_k của RL, có thể xét minh họa SGD:
theta[k+1]=theta[k]-eta[k]g_B,k(theta[k]);
phi[k+1]=phi[k]-eta[k]g_Q,k(phi[k]).
Nếu trên vùng đang xét g_B,k là L_k-Lipschitz và
||g_Q,k(w)-g_B,k(w)||<=eps_k, thì
||phi[k+1]-theta[k+1]|| <= (1+eta[k]L_k)||phi[k]-theta[k]||+eta[k]eps_k.
Đây chỉ là bound tracking có giả thiết, không là dominance hay preservation
theorem. Không tự áp dụng cho STE có discontinuity, Adam với optimizer state,
hoặc pilot SFT so với original GRPO; objective mismatch tạo thêm sai lệch.

## 3. Dữ liệu QAT thông thường nên là gì?

QAT không có một dataset bắt buộc. Với math pilot này, đối chứng dữ liệu rẻ và
cùng domain là **cùng training prompt IDs nhưng dùng lời giải đầy đủ gốc**,
không chỉ đáp án boxed, không dùng Wiki/CNN trái domain làm baseline yếu.
H+ là responses do model tạo trên các prompt ấy, gồm nhiều response/prompt và
lịch sử nhiều policy. Cùng prompt không đồng nghĩa cùng supervision target.

Nếu hỏi liệu lịch sử nhiều policy có hơn final-teacher-generated data, cần
đối chứng generation từ thetaT cùng prompt pool/filter/budget; gold-solution
control chưa tách được hiệu ứng lịch sử khỏi phong cách response model-generated.
Đó là một câu hỏi sau, không cần gom vào bước đầu.

Giữ prompt pool/multiplicity, quant recipe/calib data, init (ở data comparison),
optimizer/runtime và budget. Vì target lengths khác nhau,50steps không tự
đồng nghĩa cùng số loss tokens. Khóa quy tắc batching/token budget trước;
không cắt lời giải tùy tiện/chèn EOS giả để ép token count. Nếu phải đổi schedule
so với pilot, rerun matched pair, không gọi reuse pilot là exact-controlled.
Report unique prompts, responses, duplicated targets, computed/loss tokens và
wall time. Không tune bằng MATH500 hoặc chọn samples theo test outcome.

## 4. Thiết kế ít nhánh nhất, phân biệt đúng các câu hỏi

| Arm | Init | Supervision | Objective | Ý nghĩa |
|---|---|---|---|---|
| A, đã có | theta0 | H+ lịch sử RL | QAT-SFT | Phương pháp hiện tại |
| B, ưu tiên nếu kiểm tra lập luận mới | thetaT BF16 đầy đủ | Chính H+ | Cùng QAT-SFT | Học lại từ gốc vs sửa final, chia sẻ cùng dữ liệu |
| C, chỉ cần khi kiểm tra nguồn dữ liệu | theta0 | Lời giải gốc, cùng prompts | Cùng QAT-SFT | Giá trị của response từ RL so với supervised targets gốc |

A-B giữ toàn bộ1845records/868424tokens/50batches, cùng fresh optimizer và
hyperparameters. Baseline B giữ full BF16 thetaT rồi chèn QDQ; không handicap
bằng cách chỉ cho nó packed FP4 đã mất phần residual. Không gọi B là QAD vì
không dùng KL. Một learning-rate setting là controlled pilot, không phải best
possible QAT. Xuất và đo BF16-off lẫn nativeNVFP4 cho cả hai.

A-C là data-source comparison. Không so A với thetaT+gold rồi quy mọi chênh
lệch cho data: khi đó cả initialization và data đều đổi. Ba điểm này không
ước lượng tương tác đầy đủ của init x data; không cần full2x2 cho pilot đầu.

Chỉ một run B bổ sung đã trả lời trực tiếp giả thuyết user vừa nêu. C có thể
để sau. Không thêm curriculum/PG/KL/new models chỉ để làm đầy bảng.

## 5. "Gốc" trong fidelity là final BF16 sau RL

Anchor pi_T phải là checkpoint mà sản phẩm muốn giữ năng lực/hành vi; theta0
chỉ là learner init. PTQ không update bằng gradient nhưng vẫn đổi phép tính
và policy; QAT có gradient update cũng không mặc định kém ổn định. Phân biệt
behavioral drift, seed variance và benchmark accuracy.

NVIDIA QAD report Sec3.1/Table1 báo một thí nghiệm: BF16/QAT cùng CE0.408 nhưng
QAT KL với teacher0.311, QAD0.004. Đó là bằng chứng trong setting của họ rằng
giữ loss không đủ giữ distribution. QAD tối ưu KL với final BF16 teacher nên
có mục tiêu fidelity trực tiếp; không gộp nó với task-loss QAT rồi nói không
nhắm BF16. Nó cũng không đảm bảo mọi hành vi trên mọi input chưa quan sát.
https://arxiv.org/html/2601.20088v3#S3.SS1

CPU audit trên raw MATH500 hiện có, anchor finalGRPO BF16 đúng347/500:

| Variant | Đúng/500 | Anchor đúng -> sai | Anchor sai -> đúng |
|---|---:|---:|---:|
| FinalGRPO -> PTQ NVFP4 | 300 | 79 | 32 |
| QART learned weights chạy BF16 | 347 | 20 | 20 |
| QART learned weights packedNVFP4 | 326 | 62 | 41 |

Đây là outcome regression, không phải text/token/distribution agreement.
QART packed đúng hơn PTQ26câu gồm net+17 trong nhóm anchor từng đúng và+9
trong nhóm anchor từng sai. Có cả giữ năng lực cũ tốt hơn và chuyển đổi hành vi.
Không claim nguyên vẹn teacher. Raw: local_runs/QART_ANCHOR_REGRESSION_AUDIT.json.

## 6. Một mệnh đề đủ để giữ greedy output trên prompt đã xét

Tại từng prefix do teacher greedy sinh, gọi logits sau decoder processing
z_T,z_Q trên cùng tập candidate hợp lệ hữu hạn và margin
m_t = z_T[a*_t] - max[b != a*_t] z_T[b], với m_t>0.
Nếu ||z_Q(s_t)-z_T(s_t)||_infty < m_t/2 tại MỌI prefix ấy, kể cả EOS, cùng
decoder/logit processors, thì student chọn cùng token ở mỗi bước. Chứng minh:
z_Q[a*]-z_Q[b] >= m_t-2||z_Q-z_T||_infty >0; quy nạp các prefix trùng nhau.

Đây là điều kiện đủ cho chuỗi đã xét, không phải bảo đảm mọi input. Cả PTQ,
QAT, QAD và QART đều có thể thỏa hoặc vi phạm. Current SFT objective không
trực tiếp ràng buộc margin/logit error này. Không suy từ mean KL nhỏ hoặc
benchmark accuracy bằng nhau ra mọi greedy token đều được giữ.

## 7. Bộ đo gọn, không cần thêm training để có khái niệm fidelity

- Full Dev/MATH500 accuracy như cũ và paired regression với final BF16 anchor:
  P(student sai | teacher đúng), giữ riêng P(student đúng | teacher sai).
- Một frozen heldout prefix/probe set theo phạm vi hành vi cần giữ. So cùng
  prefix: NLL trên token teacher, top1 agreement, KL nếu đủ logits; topk+tail
  approximate phải ghi rõ, không gọi fullKL. Không so logits tại hai prefix khác.
- Nếu claim broad preservation, cần small representative out-of-training-domain
  probes. Math accuracy không đại diện mọi instruction/safety/style behavior.
- Seed stability cần independent histories/appropriate repetition, không chỉ
  đổi learner seed trong một pipeline deterministic rồi gọi là nhiều trial độc lập.

Nếu ưu tiên giữ policy finalBF16, phải xem fidelity là guardrail cho chính
QART; không dùng lo ngại drift để bác QAD nhưng miễn kiểm tra cho method mình.
Nếu chỉ claim quality/cost adaptation, cho phép hành vi thay đổi và báo rõ.

Không có GPU nào được bật trong lượt thảo luận này. Chưa chốt hay launch B/C.
