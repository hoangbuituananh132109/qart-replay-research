# QART lượt chính — model/data và train qua các workspace rảnh

2026-12-05, Asia/Bangkok. **ĐỀ XUẤT ĐỂ THẢO LUẬN, không phải cấu hình đã được
user chốt hoặc lệnh chạy.** User cho biết có thể dùng2–8B200 tùy thời điểm,
chạy qua nhiều đợt rảnh; muốn môi trường mang sang workspace khác được.
Chưa tải model/data, sửa trainer, chạy GPU hoặc đổi release bàn giao.

## 1. Lựa chọn đề xuất

**Một model:** `Qwen/Qwen3-8B-Base`, BF16/full weights. Model card ghi8.2B,
pretraining-only, native32,768context. Đây là nguồn để tự tạo một đoạn RL mới;
không cần tải một teacher lớn khác. Giữ theta0 làm reference, tạo thetaT bằng RL,
sau đó các learner quant dùng cùng history. Base không có instruction-mode
switch think/nothink; prompt toán và termination được khóa rõ.

Lý do chọn: quy mô vừa với2–8B200; dense transformer; native context đủ cho
reasoning16k mà không cần thêm context-extension experiment. Qwen2.5-Math-7B
có config gốc4096, nên không chọn nó làm mặc định nếu muốn trần response16k.
NVIDIA có release NVFP4 của Qwen3-8B post-trained: đó là tiền lệ kỹ thuật cho
family, **không phải bằng chứng Base8B QAT/export của ta đã PASS**.

**Một nguồn train:** `agentica-org/DeepScaleR-Preview-Dataset`, khoảng40,315
records trước lọc. Card công bố nguồn AIME1984–2023, AMC trước2023, Omni-MATH,
Still; có `problem`, `answer`, `solution`. Chỉ dùng problem và gold để tạo reward
RL; lời giải có sẵn không trở thành SFT warmup hoặc thay thế rollout tự thu.

Mục tiêu chọn corpus lớn hơn pilot1024 là có đủ trải nghiệm và đường học dài.
Khả năng có mixed groups cho Base8B vẫn là giả thuyết, không suy từ kích thước.
DAPO17k không được thêm thành nguồn thứ hai trong lượt chính này.

## 2. Split và manifest

- Pin model/dataset revisions sau khi thống nhất; mọi transfer có file/hash manifest.
- Loại exact/normalized duplicates với Dev/test, kiểm tra near-duplicate/provenance
  flags; không tự tuyên bố sạch contamination chỉ dựa trên tên dataset/năm AIME.
- Từ phần đủ điều kiện, lấy Dev1024 câu bằng seed cố định trước training; train
  dùng phần còn lại. Số train thực tế chỉ được ghi sau audit, không hứa đúng40k.
- MATH500 là benchmark chính; AIME2024/2025 là secondary reporting, không dùng
  AIME<=2023 làm heldout vì có trong nguồn train. Test không dùng cho scheduler,
  early stop, chọn teacher/recipe hoặc difficulty filtering.
- Calibration dự kiến512 train-only prompt; cùng danh sách cho mọi pipeline,
  ghi numeric quantizer state riêng. Recipe giống nhau không làm scales giống nhau.
- Verifier v2 phải kiểm tra gold đầy đủ/các đáp án cần thiết và parsed prediction;
  có CPU cases cho multi-answer, equivalent forms, no-box, timeout và truncation.
  Đây là source RL mới. Không sửa reward/labels của history1.5B đã công bố.
- Chọn một thứ tự prompt nguồn bằng seed cố định rồi giữ qua các epoch; replay
  theo chronology thực đã sinh. Chưa làm curriculum/shuffle comparison.

## 3. Card nháp cho source RL đến plateau

| Trường | Đề xuất |
|---|---|
| Question | Tạo một BF16 RL source ổn định đủ dài để đánh giá reuse cho quant |
| Model | Qwen3-8B-Base, full BF16 train/rollout, không hidden SFT |
| Data | Một corpus DeepScaleR đã decontam; fixed Dev1024 |
| Algorithm | Synchronous GRPO; G8; verifier correctness; không length reward |
| Global batch | 64 prompt/update nguồn,512rollout; không đổi theo số GPU |
| Length | Prompt<=2048, response<=16384, natural EOS; tổng<=18432<native32768 |
| Optimizer start | LR1e-6, warmup20actual updates, sau đó constant; micro1 + gradient checkpointing |
| Validation | Fixed Dev avg@4 mỗi100actual updates; cùng seeds/parser/ceiling |
| Planning horizon | Dự trù1000–3000updates; không coi số bước này là convergence guarantee |
| Stop decision | Dev plateau kèm guardrails; hoặc hết run-card budget → báo chưa plateau |
| First useful gate | Inventory/API CPU; một smoke khôi phục exact init; diagnostic256 train prompts/G8 |
| Success scope | Operationally stable source; không phải kết quả xác nhận QART thắng baseline |

Mốc1000–3000 chỉ để lên kế hoạch, chưa phải GPU-hour cap. Chốt ngân sách từng
đợt và cadence checkpoint sau inventory/đo steady-state. Không ước lượng số giờ
bằng cách nhân từ smoke1.5B hoặc mặc định8GPU luôn có. Các tham số trên đều đang
là đề xuất, chưa ghi đè `config.json` cũ.

Diagnostic đầu đo f0/fm/f1, lengths/finish reasons và parser validity trên train.
Ví dụ f0>80% cùng fm<10% là cờ operating-point mismatch cần báo để thảo luận,
không phải lý do tự tạo warmup SFT/difficulty heuristic. Không dùng test để cứu setup.

## 4. “Bão hòa” là một tiêu chí quan sát, không phải định lý

Đề xuất bắt đầu xét sau ít nhất400updates. Mỗi100updates đánh giá Dev avg@4.
Một ứng viên plateau là không tăng best Dev quá1 điểm phần trăm trong400updates
gần nhất, training-reward window cũng không có xu hướng tăng bền vững, và:

- Cap-hit không tăng che khuất tiến bộ; các mẫu truncation không bị gán là reasoning
  kém. Nếu ceiling là vấn đề phải sửa protocol có ghi nhận, chưa gọi plateau.
- Gradient/update norms hữu hạn và khác0 khi có mixed signal; signed GRPO loss
  gần0 không đủ kết luận gradient nhỏ. Log behavior/train-logprob ratio mismatch.
- Không phải verifier lỗi, learning rate bị về0, hoặc gần toàn bộ group0/G/G/G.
- Báo paired prompt uncertainty. CI chứa0 **không chứng minh tương đương/plateau**;
  ngưỡng1pp là engineering rule đang đề xuất, không chứng nhận global convergence.

Checkpoint chọn theo Dev; test chỉ dùng ở các mốc đã định trước. Sau source RL,
replay learners cũng cần đường học theo consumed tokens và cùng budget giữa các
nhánh. Một pass history không mặc nhiên nghĩa learner đã hội tụ; chốt số pass/
update cap chung sau khi biết history size, trước khi chạy các adaptation branches.

## 5. Phân bổ GPU — systems profiles để thảo luận

| GPU đang cấp trong một workspace | Rollout workers | Train workers |
|---|---:|---:|
| 2B200 | 1 | 1 |
| 4B200 | 2 | 2 |
| 8B200 | 4 | 4 |

Đây là điểm xuất phát, không phải topology đã benchmark hoặc engine binding đã
hoạt động. Rollout TP1/replica; training dùng DP/FSDP phù hợp với engine có sẵn.
Log topology thật và role time rồi chọn phân chia phù hợp. Extra GPU không tự
làm tăng global batch, G, learning rate hay dữ liệu mỗi scientific update.

Với DDP gradient averaging, global token normalization phải được kiểm tra chính
xác: cần đồng bộ token count và xử lý world-size factor, không chia mẫu số hai
lần. Microbatch/gradient accumulation có thể đổi để giữ global objective/budget.
Rollout luôn dùng current BF16 policy; chỉ đồng bộ sau update hoàn tất, không
chuyển sang stale asynchronous rollout để tăng utilization.

Engine cụ thể chốt theo báo cáo môi trường: ưu tiên framework RL/vLLM đã có API
và checkpoint support phù hợp. Không tự cài đè NeMo image, không kéo stack mới
qua terminal offline và không scale prototype HF sampler chậm lên một cách mù.

## 6. Môi trường mang qua workspace khác

1. Cố định image/runtime profile nếu operator chọn được cùng image, code commit,
   offline wheels cần thiết, model/data manifests và một workspace persistent riêng.
   Không giả định một venv copy nguyên chạy trên mọi Python/CUDA/container.
2. Paths là input của binding: code/model/data/checkpoint/output và các GPU được
   scheduler cấp. Không hardcode `/root`/`/data` hoặc chiếm GPU ngoài allocation.
3. Mỗi đợt mới kiểm tra packages, driver, file hashes và workspace mapping bằng
   CPU trước. Nếu runtime khác, ghi thành systems change và kiểm tra tương thích.
4. Lưu checkpoint đủ model, FP32-master/optimizer, scheduler, RNG/sampler seeds,
   prompt/epoch cursor, global optimizer step, behavior-policy version và history
   commit cursor. Weights-only không phải exact training resume.
5. Checkpoint có COMPLETE receipt sau khi ghi xong. Chỉ chuyển workspace/world
   size ở boundary đã commit; không nhận checkpoint đang ghi hoặc state nửa update.
   Attempt cũ và batch sau checkpoint chưa được nối vào nhánh chính phải giữ để audit.
6. Nếu đổi train world size, dùng định dạng state có resharding/model+optimizer
   support và test thực tế2→4→2 trước khi tin tưởng. PyTorch DCP có cơ chế load
   khác world size; code hiện tại của ta chưa triển khai/kiểm chứng điều này.
7. Giữ batch/request IDs và sampler seed theo logical IDs, không theo PID/rank;
   vẫn không hứa bitwise parity khi kernel/batch/world size đổi. Tất cả downstream
   branches của một comparison phải dùng đúng cùng history đã chốt.
8. Retain hai complete resume checkpoints gần nhất, best/milestone model-only và
   mọi trajectory; log checkpoint I/O time/bytes. Full8.2B Adam/master/grad/params
   theo cách lưu có thể rất lớn: 16bytes/param là khoảng131GB thập phân trước
   overhead, không phải footprint đã đo. Kiểm tra disk/I/O trước cadence dày.

Đây là yêu cầu cho company adapter sắp làm, không phải tính năng đã có trong ZIP
handoff19.7MB. Inventory vẫn là first task của agent phía công ty.

## 7. Những pipeline cần cho câu hỏi chính

Một source BF16 RL đã plateau tạo cùng thetaT/history cho:

| Pipeline | Vai trò |
|---|---|
| thetaT BF16 → PTQ NVFP4 | Mốc deployment rẻ, không thêm gradient adaptation |
| BF16 replay từtheta0 → PTQ | Cùng lịch sử; tách học lại BF16 khỏi quantized forward |
| QART replay QDQ từtheta0 → native NVFP4 | Core phương pháp |
| Recovery QAT từthetaT trên cùng history → native NVFP4 | Đối chứng init/recovery công bằng |

Đánh giá C0 và thetaT BF16 là references, không thêm một training branch. Budget
adaptation/data/order/recipe và phương pháp chọn checkpoint được khóa chung.
KL, shuffle, moving teacher,2bit/model lớn khác không nằm trong lượt chính đầu.
Một source seed đủ để kiểm tra quy mô lớn hơn; claim xác nhận mạnh hơn cần replication,
không tự biến kế hoạch này thành yêu cầu chạy tất cả seeds ngay.

## 8. Nguồn và các quyết định còn mở

- [Qwen3-8B-Base model card](https://huggingface.co/Qwen/Qwen3-8B-Base),
  [config](https://huggingface.co/Qwen/Qwen3-8B-Base/raw/main/config.json).
- [Qwen2.5-Math-7B config](https://huggingface.co/Qwen/Qwen2.5-Math-7B/blob/main/config.json).
- [DeepScaleR dataset card](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset).
- [NVIDIA Qwen3-8B-NVFP4](https://huggingface.co/nvidia/Qwen3-8B-NVFP4): family precedent,
  không phải Base checkpoint hoặc QART training result.
- [PyTorch DCP recipe](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html):
  resharding mechanism; exact version/binding còn phải kiểm tra offline.

Đã xác minh primary sources ngày2026-12-05. User còn cần thống nhất model/data,
các ngưỡng/cadence, run-card budget, rồi pin revisions. Agent cần trả inventory
image/packages/storage để chọn engine và cách đóng gói. Không có download model,
GPU run hoặc thay đổi source/evidence1.5B trong lượt đề xuất này.
