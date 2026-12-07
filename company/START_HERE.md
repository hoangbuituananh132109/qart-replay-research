# Bàn giao QART cho Claude dùng DeepSeek trên máy công ty

**UPDATE2026-12-07:** active scope chuyển sang model nhỏ trước; đọc
`SMALL_MODEL_PLAN.md`.1.7B là ưu tiên đầu,4B sau,8B deferred. Các ZIP ngày12-05
là snapshot cũ; ưu tiên source/prompt current trên nhánhresearch. Chưa thuê/chạy
GPU hoặc training. Dataset8B vẫn dùng raw problems/golds, cần retokenize view.

## Lượt hiện tại: model nhỏ, chỉ kiểm tra môi trường/resume

Ưu tiên **Qwen3-1.7B-Base + DeepScaleR**,4B và8B ở các lượt sau. Đọc `SMALL_MODEL_PLAN.md`,
`STUDY_LOCK.json` và dùng nguyên prompt `FIRST_TASK_CLAUDE.md`.
Chưa train, chưa load model weights, chưa chạy CUDA smoke; trả báo cáo về trước.
Khả năng đổi workspace/số GPU hiện **NOT_TESTED**, không phải tính năng đã sẵn sàng.

Hai gói riêng, tải ở máy có mạng rồi chuyển thủ công:

1. [Code mới](https://github.com/hoangbuituananh132109/qart-replay-research/releases/tag/env-resume-8b-2026-12-05):
   `qart_company_env_resume_20261205.zip`, giải nén làm root code.
2. [Data HF private](https://huggingface.co/datasets/TuanAnhHoangBui/qart-deepscaler-8b-20261205):
   `qart_deepscaler8b_data_v1_20261205.zip`, giải nén vào `data8b/` trong root code.
   Hướng dẫn và checksum: `DATA_TRANSFER.md`. Không chứa model weights.

Chạy các lệnh trong `FIRST_TASK_CLAUDE.md`, viết hai assessment rồi gửi
`company_reports/return_env_resume_001/report.zip` về đây. Không chạy các runbook
historical bên dưới cho lượt mới. Root `config.json` vẫn là cấu hình pilot1.5B.

## 1. Đọc và làm việc theo vai trò

Người nghiên cứu giữ motivation, phương pháp, quyết định thí nghiệm và phân tích.
Agent phía công ty đọc code/tài liệu offline, kiểm tra môi trường, chuẩn bị binding
và thực thi run đã thống nhất; trả báo cáo văn bản nhỏ. Không cần cho người nghiên
cứu SSH/quyền chạy vào máy công ty.

Repo public chứa code và evidence của nghiên cứu đã chạy bằng tài nguyên thuê cá
nhân. Không tự commit/push model, dữ liệu hoặc báo cáo nội bộ công ty lên repo.
Công cụ báo cáo chỉ ghi file cục bộ, không có chức năng upload.

## 2. Gói historical 1.5B — chỉ tham khảo/tái lập pilot cũ

Tải release ZIP `qart_offline_handoff_20261205.zip` bằng trình duyệt ở máy có mạng,
chuyển thủ công vào công ty, rồi giải nén trong một thư mục làm việc riêng. ZIP có:

- Source code, tests, `AGENTS.md`/`CLAUDE.md`, paper framing và phần toán.
- `assets/prepared/`: train1024, Dev256, MATH500500 và metadata nguyên gốc.
- `assets/source_rl/`: 50 behavior Parquet + 50 teacher-forced-logprob Parquet,
  SHA sidecars và source metadata; đầy đủ3200rollout, không phải chỉ positives.
- `assets/replay_manifest.json`, `assets/calibration_manifest.json`,
  `assets/quantizer_inventory.json`: manifest1845 positive records/868424tokens,
  calibration128records/78591tokens, quantizer contract.
- `local_runs/qart-avg4-s42-20261205-a01/{report,independent_audit}.json`: reference
  evidence nhỏ để CPU math checks hoạt động trong ZIP.
- `HANDOFF_MANIFEST.json`: SHA-256, kích thước từng file và exact source commit.

**Không có model weights, optimizer/RNG tensors hoặc wheelhouse.** File
`assets/source_checkpoint0_COMPLETE.json` chỉ là receipt, không phải checkpoint.
Repo code-only không chứa asset ZIP; lấy ZIP ở release nếu cần data/history.

Tại thư mục gốc sau giải nén:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
python -m company.offline_handoff verify --root .
python -m unittest discover -s tests -p test_offline_handoff.py -v
python -m company.offline_handoff preflight --output company_reports/environment_001
```

Lệnh cuối tạo `company_reports/environment_001/small-report/report.zip` và
`summary.json`/`REPORT.md`. Gửi bộ này lại để bàn bước tiếp. Không gọi torch/CUDA,
không load model, không sinh/train trong bước mặc định.

Nếu cần kiểm kê các GPU **đang có sẵn**, thêm `--probe-gpu` ở một output mới:

```bash
python -m company.offline_handoff preflight --probe-gpu --output company_reports/environment_gpu_001
```

Đây chỉ là read-only `nvidia-smi`/topology, không giữ GPU hoặc chứng minh training.
Khi đã biết đường dẫn model local, truyền `--model` với đường dẫn ấy vào preflight.
Không đi tìm/download model qua mạng từ terminal công ty.

## 3. Model và môi trường: điều gì đã biết, điều gì còn thiếu

Base: `Qwen/Qwen2.5-Math-1.5B`, revision
`4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2`.
Trang nguồn để tải thủ công ở máy có mạng:
[pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/tree/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2).
Operator cung cấp directory local chứa weights/config/tokenizer, hoặc bản step0
gốc có receipt phù hợp. Tương đương tên model không tự chứng minh tensor/file hash
giống nhau. Final RL weights cần cho recovery/KL cũng chưa nằm trong ZIP.

| Mục | Historical collector | Matched QAT/native evaluation |
|---|---|---|
| torch | 2.6.0 | 2.14.0+cu130 |
| transformers | 4.51.3 | 5.20.2 |
| vLLM | collector dùng HF generation | 0.33.0 |
| ModelOpt | không dùng ở RL BF16 | 0.48.0 |
| Math-Verify | 0.9.0 | 0.9.0 |
| GPU evidence | L40S | B200 native NVFP4 |

Root `requirements.txt` là collector cũ. **Không chạy cài toàn bộ file ấy vào
NeMo notebook đang có.** Trước hết gửi inventory package/GPU và local model path.
Nếu NeMo26.08 đã có dependencies thì kiểm tra API trước. Helper bàn giao chỉ cần
Python stdlib; tests khoa học khác có thể cần NumPy/PyArrow/Torch/Math-Verify.

Native NVFP4 W4A4 đã đo trên B200. H200/Hopper là runtime/backend khác, có thể
chạy weight4/activation16 tùy đường phục vụ; không tự gọi đó là cùng compute
regime. QDQ simulation không phải bằng chứng packed serving đã chạy.

## 4. Bản đồ code và những chỗ phải chuyển trước khi train

| File | Vai trò / ràng buộc |
|---|---|
| `qart/policy.py` | BF16 sampler, completion logprob, GRPO loss, FP32-master Adam |
| `qart/trainer.py` | Collector synchronous, lưu rollout trước update, immutable receipts |
| `qart/sft_data.py` | Lọc reward1; giữ source/group/sample order/masks; exact counts |
| `qart/sft_trainer.py` | Completion-only SFT, global token denominator trong mỗi source batch |
| `qat_train.py`, `qat_support.py` | Vendor NVFP4 QDQ/STE, calibration freeze, state-preserving export |
| `replay_kl.py`, `kl_train.py` | Optional final-teacher KL; không phải core |
| `avg4_eval.py`, `avg4_protocol_20261205.json` | Parser chuẩn/current seeds/context4k/avg@4 |
| `modal_*.py`, `*_runner.py` | Historical orchestration; có bindings `/root`/`/data`, GPU/timeout assumptions |
| `qart/prepare.py` | **Online historical preparation**; không chạy trên máy công ty |
| `company/offline_handoff.py` | Inventory/report/file-integrity checks, không có trainer |

Company training adapter **chưa được xác minh**. Task đầu của Claude là đánh dấu
chính xác những hardcoded path/import/API cần chuyển. Đừng chạy nguyên xi Modal
runner, tạo fake PASS gate hoặc xóa assert. Giữ source manifests/sidecars nguyên
gốc; lưu mapping local paths trong binding/config mới; hash exact company source.

Source metadata có `/data/...` là đường dẫn provenance cũ, không phải lời yêu cầu
ghi vào `/data` của công ty. Chọn một workspace riêng; đừng symlink/move shared
storage root hoặc ghi đè checkpoints cũ để làm code chạy.

Sau inventory, chuyển binding/paths trước, giữ nguyên objective và science. Một
CPU/API gate cần qua trước forward/backward smoke. GPU smoke/training là nhiệm vụ
tiếp theo theo run card thống nhất, không được launch từ historical proposal.

## 5. Những thông số phải giữ khi tái lập pilot

- Source RL50/G8/8prompt-step; temperature1, response3072, prompt<=1024; synchronous.
- Replay1845positive/377prompt/868424completion tokens/50updates; một pass, no shuffle,
  no packing; đúng masks/EOS; chín capped positives không thêm EOS.
- Full shadow weights, LR1e-6, warmup5, clipnorm1, micro1; cùng regime cho control.
- NVFP4_DEFAULT_CFG/max,196weight +196input quantizers, train-only calibration128.
  Global calibration buffers frozen; vendor dynamic block scaling còn hoạt động.
- Current native eval: full-reference/full-response Math-Verify, T1/top_p1,
  native4k,4sample/câu, natural EOS, cùng request seed map. CC là systems knob phải
  log rõ. Không dùng benchmark để chọn data/threshold; không đổi reward cũ âm thầm.
- BF16-off, QDQ, packed/native là ba mức evidence khác nhau. Package/CPU PASS không
  có nghĩa gradient đúng hoặc native chất lượng tốt.

Reference MATH500 avg@4: RLBF1647.90%; RL→PTQ38.25%; matchedSFT→PTQ40.55%;
coreQART43.35%; recovery43.40%; optionalKL44.95%. Một source seed/50step chưa
bão hòa; chưa chứng minh chronology, from-origin dominance hoặc fidelity.

## 6. Gửi báo cáo gọn sau mỗi mốc có ích

Tại root repo, dùng directory run thực tế và một output directory mới:

```bash
python -m company.offline_handoff report --run-dir company_reports/environment_001 --output company_reports/return_001
```

`return_001/report.zip` <=512KiB; `REPORT.md` có error/log tail và `summary.json`
có selected metrics/counts. Công cụ không đọc weights/full trajectories; credential
patterns thông dụng được che. Agent kiểm tra nội dung trước khi đưa cho user; file
nào quá lớn/bị lược bỏ đều ghi warning. Không có uploader hay cloud callback.

Báo cáo kết luận của agent nên ghi ngắn:

1. Run/attempt ID, source commit, phase, trạng thái, output path.
2. Actual GPU/package/model IDs; config diff so với reference nếu có.
3. Step/records/tokens, loss branches, gradients, memory/timings, cap/finish reasons.
4. Eval protocol/counts/accuracy nếu thực sự đã eval; tách BF16/QDQ/native.
5. Lỗi + stack cuối; còn process nào của run đang sống; checkpoint đã lưu ở đâu.
6. Đề xuất **một** việc tiếp theo và chi phí dự kiến, không tự mở thêm matrix.

Đọc trước `QART_METHOD_AND_MOTIVATION.md`, phần toán và báo cáo avg@4 để giữ claim
đúng mức. Người nghiên cứu sẽ phân tích báo cáo này và quyết định bước tiếp theo.
