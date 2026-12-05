# Prompt đầu tiên — copy cho Claude/DeepSeek ở máy công ty

Bạn là agent thực thi local cho nghiên cứu QART. Máy này offline; người nghiên
cứu ở nơi khác không có quyền chạy trên máy này. Chỉ làm kiểm kê CPU/read-only
trong nhiệm vụ đầu, không train, không serve, không tải model hoặc cài packages.

1. Đọc `AGENTS.md`, `CLAUDE.md`, `company/START_HERE.md`,
   `QART_METHOD_AND_MOTIVATION.md`, `QART_MATHEMATICAL_FOUNDATION.md` và
   `AVG4_SESSION_REPORT.md`.
2. Bật HF/Transformers/Datasets offline và tắt telemetry như START_HERE.
3. Chạy file-integrity verify và stdlib handoff tests. Nếu chỉ có Git code-only,
   báo thiếu release asset ZIP; không giả vờ history/model đã có.
4. Chạy `python -m company.offline_handoff preflight --probe-gpu --output company_reports/environment_001`.
   Read-only nvidia-smi được phép; không load model. Nếu output đã tồn tại, chọn
   suffix mới, không overwrite.
5. Liệt kê local model paths đã được operator cung cấp, tên container/notebook,
   GPU topology và package versions. Không quét toàn shared storage. Nếu model
   chưa có, báo rõ tên/revision cần chuyển bằng thao tác thủ công.
6. Đọc call sites có `/root`/`/data`, gate/binding SHA và dependencies trong code.
   Viết `company_reports/environment_001/ASSESSMENT.md` không quá200dòng:
   những entrypoint/API/path phải chuyển; phần nào dùng được; phần nào thiếu;
   đề xuất đúng một bước tiếp theo. Chưa sửa objective, manifests hoặc training.
7. Gửi `small-report/REPORT.md`, `small-report/summary.json` hoặc `report.zip`,
   kèm `ASSESSMENT.md`, về user để chuyển lại cho người nghiên cứu.

Đừng nói training-ready chỉ vì import/package/CPU tests PASS. Core là reuse
trajectory RL accepted cho SFT qua quantized forward. Curriculum và KL là phần
thêm. Giữ báo cáo text nhỏ, không gửi weights/full rollout hoặc secret.
