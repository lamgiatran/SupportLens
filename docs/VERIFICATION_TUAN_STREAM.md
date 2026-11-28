# Nghiệm thu nhánh tích hợp của Tuấn — 28/11/2026

Nền PR #5: `8b1c2da`. Phần generator/prompt/cache/deadline của Lâm giữ nguyên.
Tuấn thêm worker nhận NDJSON, UI stream và kiểm soát lifecycle hội thoại;
phần API chỉ thêm `banking_methods` và kiểm tra phương pháp chưa được nạp
trong `banking_response()` để dùng chung cho cả JSON và stream.

## Test tự động

**182 passed, 2 skipped**, một cảnh báo deprecation Starlette/AnyIO.
Hai ca skip thuộc Course-77 vì môi trường chưa cài NLTK; chúng không phải
test Banking hoặc stream. `pip check` không phát hiện dependency hỏng.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

`tests/test_ui_stream.py` kiểm tra start/delta/done/error, HTTP không phải
JSON, EOF thiếu done, response sai request/citation, hủy đóng transport,
phản hồi đến muộn và UI khi reset/đổi mode/đổi transport. Chỉ câu trả lời
cuối có `decision=answer` được lưu thành lời assistant.

## UI với HTTP và model thật

Streamlit AppTest chạy chính `ui/app.py`, gọi API Uvicorn ở cổng 8010,
retrieval R1 và Ollama `qwen2.5:3b` prompt v2 thật; không monkeypatch HTTP,
encoder hoặc model trong lần nghiệm thu này.

| Tình huống | Kết quả quan sát |
|---|---|
| `How do I change my address?` | Có nguồn trước khi done, có chữ tạm hiện dần, kết thúc `answer` với hai citation. UI chốt theo `done.response`. |
| Hủy `How do I renew my driver license online?` sau khi có chữ | Nguồn và chữ tạm đã xuất hiện; sau hủy không còn chữ tạm, không thêm history assistant. Nhật ký generation local ghi `cancelled`. |
| Reset sau hủy | Câu hỏi, history, records, latest và handle stream đều được xóa. |
| Hỏi dự đoán số xổ số ngày mai | Kết thúc `handoff`, reason `generator_insufficient_evidence`, không giữ chữ tạm. |
| Ba câu Banking H1 của Cầu | Expected, standalone, API và UI khớp 3/3. UI chỉ cho H1; H2 trả 422 có mã lỗi. |

Hai nguồn của ca answer:

- `374debda139827f80604`
- `bd3555d7bb74aee51e12`

Lượt answer quan sát được: tổng API 9,812.62 ms, TTFT riêng generator
3,832.25 ms. Đây là một ca smoke, không phải p50/p95 hoặc TTFT đo tại
trình duyệt. Không dùng việc citation ID hợp lệ để khẳng định toàn bộ câu
trả lời đã được chấm đúng về nội dung.

Model digest:
`357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
Model Qwen được tải trước. Cold load ban đầu vượt startup deadline 30 giây;
sau khi nạp model trước và khởi động lại API, generator ready với warm-up
11,906.35 ms, vẫn giữ deadline 30 giây. Banking dùng encoder local offline,
head/ngưỡng của Cầu giữ nguyên.

Công cụ điều khiển trình duyệt không khởi tạo được do lỗi runtime
`failed to write kernel assets`. Chưa có ảnh kiểm tra bằng mắt; các quan sát
UI ở trên lấy từ AppTest với API/model thật. Có thể mở UI local ở cổng 8510
để review trực tiếp.

## File bằng chứng

- [Docs-QA UI smoke](../runs/docs_qa/ui_stream/verification.json): response,
  nguồn, partial content, hủy/reset/fallback và trạng thái generator.
- [Banking trên API tích hợp](../runs/handoff50/h1_stream_integration/verification.json):
  expected/standalone/API/UI, SHA-256 artifact và runtime versions.
- Nhật ký generation local ở `runs/generation_cache/tuan-ui-integration/`:
  các bản ghi `answer`, `cancelled`, `refused`. Thư mục này được ignore.

Lệnh chạy lại và chuẩn bị runtime: [RUN_TUAN_STREAM.md](RUN_TUAN_STREAM.md).
Nhánh khác và main trên GitHub chưa được cập nhật; chưa push hoặc mở PR.
