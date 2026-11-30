# Nghiệm thu Banking H1 — 27/11/2026

Kết quả: **pass 3/3 ca bàn giao** giữa expected của Cầu, pipeline độc lập,
API HTTP local và giao diện `ui/app.py` chạy bằng Streamlit AppTest.
Không mock encoder, classifier hoặc HTTP trong lần nghiệm thu này.

Source nền: main `75ababd` sau PR #4, kèm chỉnh sửa serving/UI local.
Artifact giữ nguyên `handoff50-lr-h1-v1`, ngưỡng H1
`0.752946408449283`, encoder MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Không train lại hoặc đổi ngưỡng.

| Sample ID | Nhãn đề xuất | Score thực tế | Quyết định | Đối chiếu |
|---|---|---|---|---|
| id/valid/52 | card_linking | 0.998808805945612 | accepted | pass |
| id/valid/640 | direct_debit_payment_not_recognised | 0.9986621306493438 | accepted | pass |
| id_oos/valid/0 | card_payment_wrong_exchange_rate | 0.3239162547770529 | handoff | pass |

So sánh sáu trường `predicted_intent`, `score`, `decision`, `reason`,
`artifact_version`, `score_method`; score cho phép sai số 1e-6. Trong lần
chạy này, score API khớp cả chữ số với expected đã lưu.
Đây là kiểm tra tích hợp ba mẫu, không phải kết quả accuracy hoặc benchmark.

## Serving và UI

- `/health` và `/ready/banking` xác nhận ready, `is_mock: false`.
- UI chỉ cho chọn H1; hiện nhãn, quyết định và score của API.
- Ca chuyển người hiện lý do: model chưa đủ tin cậy để tự xử lý yêu cầu.
- Banking không gửi history và không hiện nguồn tài liệu của Docs-QA.
- Reset xóa câu hỏi, history, records và kết quả hiện tại.
- Client yêu cầu H2 nhận HTTP 422, mã `banking_method_not_supported` và
  `supported_methods: ["H1"]`, thay vì lỗi 500 từ head.

AppTest điều khiển chính app Streamlit và gọi API Uvicorn đang chạy tại
`127.0.0.1:8000`. Công cụ điều khiển trình duyệt/desktop không khởi tạo được
do lỗi runtime `failed to write kernel assets`; chưa có ảnh hoặc xác minh
bằng mắt trong trình duyệt. UI local được khởi động tại `127.0.0.1:8501`.

## Runtime và kiểm tra

Windows 11, Python 3.12.10, CPU; numpy 2.5.5, scikit-learn 1.8.0,
sentence-transformers 5.7.0, torch 2.15.0, transformers 5.24.1,
Streamlit 1.67.0. Encoder tải trước vào `data/raw/huggingface`; serving
và đối chiếu chạy với `HF_HUB_OFFLINE=1` và `local_files_only=True`.

Cold start quan sát được: API 136,908.89 ms, standalone 48,535.94 ms.
Các số này gồm nạp lần đầu trên máy phát triển, không phải request latency
hoặc p95. Không dùng chúng để kết luận hiệu năng model.

Regression: **71 passed**, một cảnh báo deprecation của Starlette/AnyIO:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_banking_h1.py tests/test_banking_serving.py tests/test_banking_comparison.py tests/test_banking_and_handoff.py tests/test_ui_workflow.py -q -p no:cacheprovider
```

`pip check`: không có dependency bị thiếu hoặc xung đột.

## Bằng chứng và chạy lại

[JSON chi tiết](../runs/handoff50/h1_acceptance/verification.json) chứa
expected/standalone/API/UI của từng câu, readiness, các kiểm tra UI,
runtime versions và SHA-256 của head/config/manifest/samples.

Chuẩn bị môi trường và biến Banking theo
[RUN_BANKING_SERVING.md, mục 8](RUN_BANKING_SERVING.md#8-nghiệm-thu-artifact-h1-của-cầu-trên-main),
giữ API chạy rồi thực hiện:

```powershell
.\.venv\Scripts\python.exe scripts/verify_banking_h1.py --api http://127.0.0.1:8000
```
