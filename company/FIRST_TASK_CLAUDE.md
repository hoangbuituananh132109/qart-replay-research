# Prompt cho Claude/DeepSeek — kiểm kê môi trường và resume, CHƯA TRAIN

UPDATE2026-12-07: ưu tiên **Qwen/Qwen3-1.7B-Base + DeepScaleR**,4B sau,8B deferred.
Đọc `company/SMALL_MODEL_PLAN.md` trước. GPU công ty đang bận; chưa thuê máy Vast.
First task vẫn chỉ inventory/resume report, không training. Data private v1 dùng
tokenizer8B; cần view retokenized/audit theo model nhỏ, không ghi đè payload cũ.
Đọc `company/STUDY_LOCK.json`: revisions, data private HF, counts/SHA và phạm vi
hiện tại. Máy này offline; người nghiên cứu ở nơi khác không có quyền chạy tại đây.
Bạn thực thi local và trả báo cáo nhỏ để thảo luận trước bất kỳ training nào.

## Phạm vi được phép

- Read-only inventory packages/image/GPU topology/storage và đọc source/API có sẵn.
- Verify code/data manifests, chạy stdlib handoff/data-recipe tests.
- Nếu dependencies đã có: CPU save/load toy state cực nhỏ bằng fixed tensors,
  không backward, không optimizer.step; phân loại đúng mức chứng cứ.
- Viết assessment rồi export report.zip <=512KiB.

**Không load model weights, train RL/SFT/QAT, CUDA forward/backward/optimizer smoke,
benchmark inference, thuê/chạy Modal, cài đè packages hoặc tải qua mạng.**
GPU world-size2→4→2 thực tế phải ghi NOT_TESTED ở lượt này. Tài liệu có API hỗ trợ
không tương đương binding của ta đã resume thành công.

## 1. Đọc nguồn và xác minh file

Đọc `AGENTS.md`, `CLAUDE.md`, `company/NEXT_STUDY_PLAN.md`,
`QART_METHOD_AND_MOTIVATION.md` và phần toán. Không chạy historical runbooks.
Code ZIP mới có `HANDOFF_MANIFEST.json` và `SOURCE_COMMIT.txt`; data ZIP riêng
được user tải từ HF private ở máy có mạng rồi chuyển thủ công. Repo public không
chứa data8B/weights. Nếu user chỉ đưa code-only Git source không có manifest,
ghi rõ provenance hiện có; không tự download phần còn thiếu.

Tại root code, giả sử data ZIP được giải nén vào `data8b/`:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
python -m company.offline_handoff verify --root .
python -m company.offline_handoff verify --root ./data8b --manifest DATA_MANIFEST.json
python -m unittest discover -s tests -p test_offline_handoff.py -v
python -m unittest discover -s tests -p test_data_recipe.py -v
python -m company.offline_handoff preflight --probe-gpu --output company_reports/env_resume_001
```

Nếu paths khác, dùng đúng directory operator cung cấp. Output đã tồn tại thì chọn
suffix mới, không overwrite. Chưa cần model weights để làm task này. Nếu có path
local do operator cung cấp, kiểm tra config/tokenizer/header và tên revision;
không load full tensors. Source JSONL dùng `id`/`answer`/`reference_solution`;
legacy trainer dùng `prompt_id`/`solution`: báo cần mapping, không tự đổi gold.

## 2. Kiểm kê môi trường trước khi chọn engine

Ghi container/notebook/image identifier nếu đọc được, Python, torch/CUDA,
Transformers, vLLM, ModelOpt, NeMo-RL/verl/TRL/Accelerate/FSDP/DCP đã cài,
GPU/driver/topology, workspace paths và dung lượng trống. Dùng metadata/inspect,
không download source để tra cứu. Không mặc định root requirements.txt là runtime
QAT: đó là collector cũ. Không quét toàn shared storage hoặc đọc file người khác.

## 3. Audit khả năng resume

Đọc cả framework đã cài và source hiện tại. Các điểm cần xác minh:

1. `qart/trainer.py::checkpoint_state` lưu model + training_state + COMPLETE receipt.
   `qart/policy.py::MasterAdam` có save state; kiểm tra thiếu restore method/entrypoint.
   Saving checkpoint không có nghĩa training loop đã có resume hoàn chỉnh.
2. State cần khôi phục: parameters/FP32-master, Adam moments/step, LR schedule,
   optimizer-step counter, epoch/prompt cursor, sampler/logical IDs/RNG,
   behavior-policy version, history-commit cursor và quantizer state nếu applicable.
3. Cùng workspace restart: engine nào thực sự restore đủ state, API nào/file nào;
   có cần code adapter không? Đừng coi load weights-only là exact resume.
4. Chuyển workspace: persistent path mapping, source/package compatibility,
   permissions và checkpoint hoàn chỉnh được nhận diện thế nào. Không copy venv
   mù qua Python/CUDA khác. Không ghi vào shared root/đè attempt cũ.
5. Đổi2/4/8GPU: optimizer/model state có stable names/resharding support không,
   global batch64/G8/global token denominator có giữ được qua accumulation/world
   size không? Không hứa bitwise parity khi kernel/world size đổi.
6. Resume chỉ ở COMPLETE optimizer-update boundary. Với batch/PENDING sau checkpoint,
   cần tránh double update, stale-policy rollouts và ghép nhầm history của attempt
   thất bại. Rollout vẫn synchronous/current-policy BF16.
7. Dùng source/API offline để nêu chứng cứ. Nếu có thể, CPU round-trip fixed
   tensors/master/moments/cursor/RNG bằng format đã có, <=10MiB và <=60s, không
   backward hoặc optimizer.step. CPU toy này chỉ chứng minh serialization/state
   mapping đã test; không được ghi GPU resharding/FSDP8B PASS. Nếu API cần CUDA,
   ghi SKIP_REQUIRES_GPU và đề xuất test sau, không tự chạy GPU.

## 4. Báo cáo về người nghiên cứu rồi dừng

Trong `company_reports/env_resume_001/`, tạo:

- `ASSESSMENT.md`: tối đa150dòng, environment + actual local asset/path status.
- `RESUME_ASSESSMENT.md`: tối đa150dòng, khả năng same-workspace restart,
  workspace migration, GPU-count change; state/gates còn thiếu và đúng một đề xuất.
- `resume_assessment.json`: keys `status`, `code_commit`, `training_started:false`,
  `engine_candidates`, `checkpoint_backend`, `model_state_restore`,
  `optimizer_master_restore`, `rng_cursor_restore`, `workspace_migration`,
  `cpu_probe`, `gpu_world_size_change:"NOT_TESTED"`, `missing_implementation`,
  `next_step`. Phân biệt API_SUPPORTED/CPU_PROBED/UNSUPPORTED/NOT_TESTED.
- `data_verification.json`: actual paths + model/source/data revisions, manifest
  hash/status, counts; không chép raw question/solution vào báo cáo.

Sau khi viết assessment, export bộ cuối:

```bash
python -m company.offline_handoff report --run-dir company_reports/env_resume_001 --output company_reports/return_env_resume_001
```

Gửi `company_reports/return_env_resume_001/report.zip` cho user chuyển về đây.
Công cụ đã gom cả hai assessment markdown và resume/data JSON; không tự upload.
Nếu probe lỗi, giữ traceback ngắn và trạng thái failed/skip; không tự sửa thành
PASS. **DỪNG sau báo cáo. Chưa train, chưa sửa engine lớn, chưa GPU smoke.**
