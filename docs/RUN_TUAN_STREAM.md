# Chạy bản tích hợp UI stream của Tuấn

Nhánh `feat/tuan-docs-stream` dựa trên PR #5 (`8b1c2da`). API generator của
Lâm được giữ lại; phần Tuấn thêm là UI nhận NDJSON, hủy/reset, nguồn/lý do
và khai báo phương pháp Banking đang nạp. Chưa push hoặc merge vào main.

Mở các terminal tại thư mục SupportLens. Dùng cổng **8010 cho API**, **8510
cho UI** để phân biệt với bản demo cũ. Không bật `--reload` khi nghiệm thu.

## Chuẩn bị một lần

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,banking,ui]" scikit-learn==1.8.0
$env:HF_HOME = Join-Path (Get-Location) 'data/raw/huggingface'
.\.venv\Scripts\python.exe scripts/prepare_banking_encoder.py
.\.venv\Scripts\python.exe scripts/fetch_tokenizers.py --include-generator
ollama pull qwen2.5:3b
```

Máy clone mới cần chuẩn bị Docs bundle theo [RUN_DENSE.md](RUN_DENSE.md).
Weights tải trước khi khởi động; request không tự tải model.

Lần nạp Qwen đầu tiên trên máy này vượt deadline 30 giây. Có thể nạp trước
model riêng rồi khởi động API; giữ nguyên deadline của generator:

```powershell
$warmup = @{ model='qwen2.5:3b'; prompt='Say OK.'; stream=$false; keep_alive='10m'; options=@{num_predict=1; num_ctx=2048} } | ConvertTo-Json -Depth 3
Invoke-RestMethod http://127.0.0.1:11434/api/generate -Method Post -ContentType 'application/json' -Body $warmup -TimeoutSec 180 | Select-Object model,total_duration,load_duration
```

## Terminal 1: API

```powershell
$env:HF_HOME = Join-Path (Get-Location) 'data/raw/huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:SUPPORTLENS_BANKING_MODE = 'real'
$env:SUPPORTLENS_BANKING_FACTORY = 'supportlens.banking_h1:load_pipeline'
$env:SUPPORTLENS_BANKING_ARTIFACTS = 'artifacts/handoff50/h1'
$env:SUPPORTLENS_DOCS_BUNDLE = 'data/processed/docs_qa'
$env:SUPPORTLENS_DOCS_GATES = 'artifacts/docs_gates'
$env:SUPPORTLENS_GENERATOR = 'ollama'
$env:SUPPORTLENS_GENERATION_DIR = 'runs/generation_cache/tuan-ui-integration'
.\.venv\Scripts\python.exe -m uvicorn supportlens.api:app --app-dir src --host 127.0.0.1 --port 8010
```

Terminal mới không đặt `SUPPORTLENS_DOCS_DENSE` khi chỉ thử R1. Nếu dùng lại
terminal cũ, bỏ biến dense và biến gate đơn `SUPPORTLENS_DOCS_GATE` trước khi
khởi động để tránh trộn cấu hình cũ.

Chờ `Application startup complete`. Mở
[health](http://127.0.0.1:8010/health): `docs_generator_ready` và
`banking_model_ready` đều true, `banking_methods` là `["H1"]`, `is_mock` false.

## Terminal 2: UI

```powershell
$env:SUPPORTLENS_API = 'http://127.0.0.1:8010'
.\.venv\Scripts\python.exe -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8510 --server.headless true
```

Mở [UI](http://127.0.0.1:8510). Chọn **Hỏi tài liệu → API thật → R1**;
giữ **Nhận câu trả lời theo stream** bật. Bỏ chọn để thử endpoint JSON.

| Thao tác | Expected |
|---|---|
| Gửi câu hỏi có bằng chứng | Hiện nguồn khi `start`; chữ tạm tăng dần ở `delta`; `done.response` chốt câu trả lời, citation và quyết định. |
| Bấm Hủy stream khi chữ đang chạy | Xóa chữ tạm, hiện trạng thái đã hủy, không lưu lời assistant; kết nối HTTP được đóng. |
| Reset hoặc đổi mode/transport lúc chạy | Hủy và tách lượt cũ; phản hồi đến muộn không xuất hiện trong hội thoại mới. |
| Generator từ chối hoặc fallback | Xóa chữ tạm; hiện nguồn hoặc lý do chuyển người từ kết quả cuối. |
| Lỗi HTTP, JSON sai, ngắt luồng thiếu `done` | Báo lỗi, xóa chữ tạm, không lưu như một câu trả lời hoàn chỉnh. |
| Banking | Chỉ chọn H1; ba câu mẫu khớp Cầu; không gửi history Docs-QA. |

Chỉ nội dung `decision=answer` đã hoàn tất được lưu thành lời assistant.
Nguồn trên UI mang nhãn **Chỉ truy xuất** hoặc **Được trích dẫn**. Chỉ số
nhận nội dung đầu đo ở Python client, không phải TTFT nhìn thấy ở trình duyệt.

## Kiểm tra tự động và bằng chứng

Kết quả đã chạy trên máy local: [VERIFICATION_TUAN_STREAM.md](VERIFICATION_TUAN_STREAM.md).

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts/verify_docs_ui.py --api http://127.0.0.1:8010
```

Lệnh thứ hai điều khiển app bằng Streamlit AppTest và gọi API/Ollama thật.
Nó lưu kết quả ở `runs/docs_qa/ui_stream/verification.json`, không thay HTTP
hoặc model bằng mock. Câu hỏi khác có thể bị gate/model từ chối; xem response
thực tế thay vì ép trạng thái `answer`.

Đối chiếu Banking trên cùng API bằng [verify_banking_h1.py](../scripts/verify_banking_h1.py),
đặt cùng các biến Banking/HF ở terminal kiểm tra:

```powershell
.\.venv\Scripts\python.exe scripts/verify_banking_h1.py --api http://127.0.0.1:8010 --output runs/handoff50/h1_stream_integration/verification.json
```

Nhật ký generation local nằm dưới `runs/generation_cache/` và không commit.
Cache `hit/replay` có thể trả chữ rất nhanh; thử một câu chưa được cache khi
kiểm tra hủy. Các ca ngắt/fallback có điều khiển còn được kiểm tra ở
`tests/test_ui_stream.py`.
