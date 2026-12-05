# Data v1 cho Qwen3-8B-Base + DeepScaleR

Repo **private**: [TuanAnhHoangBui/qart-deepscaler-8b-20261205](https://huggingface.co/datasets/TuanAnhHoangBui/qart-deepscaler-8b-20261205).
Đăng nhập tài khoản HF có quyền (đã upload bằng `TuanAnhHoangBui`) ở máy có mạng.
[Tải ZIP đã pin](https://huggingface.co/datasets/TuanAnhHoangBui/qart-deepscaler-8b-20261205/resolve/13c0fa61446adfa267d06944eeca51619ddd11e6/qart_deepscaler8b_data_v1_20261205.zip?download=true),
rồi chuyển thủ công vào máy công ty. Không chạy download/API từ terminal công ty.

- Revision: `13c0fa61446adfa267d06944eeca51619ddd11e6`.
- File: `qart_deepscaler8b_data_v1_20261205.zip`, **23,572,690 bytes**.
- SHA256: `059c7e46b6b429b43c2b9b9d22c46e2370ee9e24af245bf4f8d7bb596805746a`.
- Train37,737; Dev1,024; calibration512 thuộc train.
- Eval riêng: MATH500500, AIME202430, AIME202530. Không dùng cho training.

Tại root code, giả sử ZIP đã được operator chuyển tới:

```bash
sha256sum /path/local/qart_deepscaler8b_data_v1_20261205.zip
mkdir -p data8b
unzip -n /path/local/qart_deepscaler8b_data_v1_20261205.zip -d data8b
python -m company.offline_handoff verify --root ./data8b --manifest DATA_MANIFEST.json
```

`DATA_MANIFEST.json` ghi từng file/hash, source/model revisions và audit. ZIP có
JSONL, original source/provenance, tokenizer/config; **không có weights**.
Model BF16 phải được chuẩn bị riêng sau khi thống nhất runtime và nơi lưu.

CPU prep đã loại/cách ly1,554record theo duplicate/conflicting gold/lexical overlap/
prompt-length audit. Đây không phải chứng nhận gold đúng toán hoặc sạch semantic
contamination. Không dùng `reference_solution` để warmup SFT. Verifier gate còn
phải kiểm tra trước RL. Trường `id`/`answer` cần adapter vào schema trainer cũ;
data đã verify không có nghĩa training binding đã sẵn sàng.

Giữ corpus và reports ngoài Git public. Code/checksum/pins là public; payload mới
chỉ ở HF private. Trong giai đoạn hiện tại chỉ kiểm tra và trả báo cáo, chưa train.
