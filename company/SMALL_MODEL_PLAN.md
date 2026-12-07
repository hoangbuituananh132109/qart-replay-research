# QART: model nhỏ trước, scale sau

Quyết định user ngày2026-12-07, Asia/Bangkok: GPU công ty đang bận; ưu tiên
thí nghiệm1.7–4B trên GPU thuê giá rẻ, rồi mới scale khi có GPU lớn.
Đây là thay đổi thứ tự nghiên cứu, không phải lệnh thuê máy hoặc chạy training.
Chưa có host/SSH, ngân sách run hay báo cáo môi trường; chưa launch gì.

## Phạm vi ưu tiên

1. **Qwen/Qwen3-1.7B-Base** trước, revision
   `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
2. **Qwen/Qwen3-4B-Base** là mốc scale nhỏ tiếp theo, revision
   `906bfd4b4dc7f14ee4320094d8b41684abff8539`; chưa tự launch song song.
3. Qwen3-8B-Base giữ làm scale-up sau, không còn là lượt chạy ngay.

Không cần thêm một model2B chỉ để đủ ba kích thước. Chọn hai mốc cùng family
để giảm số biến; nếu cần2B cụ thể thì bàn riêng, không tự đổi checkpoint.
Giữ full-weight BF16 source RL, synchronous/current-policy rollout; QLoRA/LoRA
không trở thành shortcut ngầm. Giữ research question/data/control của QART.

## Data và tín hiệu trước chi phí train dài

- Giữ nguồn DeepScaleR và membership train/Dev/calibration của data private v1.
  Raw problem/gold là đầu vào. Retokenize bằng tokenizer đúng revision model
  nhỏ; không mặc nhiên dùng `prompt_token_ids` đã tạo với tokenizer8B.
- Không sửa payload/manifests8B đã công bố. Lưu view/tokenizer audit nhỏ riêng,
  so sánh prompt tokenization/length và áp dụng ceiling chung giữa các nhánh.
- Trước train dài, diagnostic không update trên128 prompt train cố định/G8 để
  đo f0/fm/f1, parser validity, length/cap-hit. Không dùng MATH500 để chọn câu
  dễ hoặc fit threshold. Nếu Base1.7B gần toàn0/G thì báo mismatch trước khi
  tiêu tiền train dài; không tự thêm SFT warmup hay đổi sang Instruct.
- Ceiling meaningful ban đầu đề xuất4096, smoke loader có thể ngắn hơn và phải
  gắn nhãn systems-only. Nếu cap-hit>5%, nâng common ceiling cho cả comparison,
  không cắt reasoning hay thêm length reward.16k của kế hoạch8B chưa phải lệnh
  áp nguyên lên3090. Khóa run card/ceiling trước source và các nhánh so sánh.

## RTX3090: có thể thử nhưng không đồng nghĩa đã fit

| Cấu hình | Phạm vi dự kiến, chưa benchmark |
|---|---|
| 1x3090/24GiB | 1.7B cần optimizer/master offload, checkpointing và luân phiên rollout/update; phải đo peak/time trước |
| 2x3090 cùng host | Ưu tiên cho1.7B nếu giá tốt; sharding/offload hoặc tách role tùy engine, không tự cộng VRAM thành một card48GiB |
| 4B trên3090 | Sau1.7B; full Adam vẫn cần sharding/offload đáng kể; không hứa fit chỉ vì BF16 weights nhỏ |

Ước lượng model-state thông thường16–18bytes/param (weights, gradients,
FP32-master/Adam; tùy implementation) là khoảng27–31GB cho1.7B,64–72GB cho4B,
chưa tính activation, KV, reference/rollout actor hay buffers. Đây là ước lượng,
không phải peak VRAM đã đo; peak của MasterAdam prototype có thể cao hơn.
G không bắt buộc mọi completion phải resident đồng thời: có thể batch generation
nhỏ, giữ cùng policy và log thứ tự, không làm stale asynchronous rollout.

CPU RAM/disk/PCIe và giá host quan trọng khi offload. Chỉ chọn máy sau khi có
offer thực tế; không mặc định3090 rẻ theo giờ sẽ rẻ hơn theo useful optimizer step.

RTX3090 không có native NVFP4 Tensor Cores. Quantized-forward QDQ/STE có thể dùng
để nghiên cứu nếu vendor path hỗ trợ Ampere, nhưng phải probe exact binding.
Không đồng nhất QDQ accuracy với native packed-serving quality hoặc FP4 speed.
Native NVFP4 serving/quality gate có thể làm một lượt ngắn trên Blackwell sau;
nếu QDQ3090 không tương thích, dừng báo lỗi, không tự viết kernel lan man.

## Thứ tự sau khi có host và run card

1. CPU/runtime/storage/topology inventory; verifier/tokenizer and resume state gate.
2. Một smoke nhỏ: actual optimizer update, checkpoint/resume; probe QDQ/STE riêng.
   Lưu evidence và khôi phục init trước scientific run. Không lấy smoke làm score.
3. Train-only competence diagnostic nêu trên; chốt khả năng học trước run dài.
4. BF16 RL source với rollout/reward/behavior logprob/train logprob và cursor đầy
   đủ; đủ dài theo Dev guardrails và budget, không gọi50steps là bão hòa.
5. Dùng đúng cùng source history cho RL→PTQ, BF16-replay→PTQ, QART-QDQ và
   recovery-QAT controls của kế hoạch chính. Native deployment eval khi có GPU
   hỗ trợ. Curriculum/shuffle/KL/moving teacher không phải expansion mặc định.

Run card cần chốt trước launch: host/rate/budget, optimizer/update cap, global
batch/G, common lengths, seeds/parser, checkpoint cadence và stop criteria.
Thay model thì tạo history/controls mới; không gộp điểm1.7B/4B/8B thành cùng một
comparison. Code hiện chưa có full portable resume; report/review trước training.

Nguồn đã kiểm tra2026-12-07: [Qwen1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-Base),
[Qwen4B](https://huggingface.co/Qwen/Qwen3-4B-Base),
[training memory components](https://huggingface.co/docs/transformers/v4.37.0/model_memory_anatomy),
[NVIDIA quantization recipes/hardware guidance](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt_recipes/ptq.md).
