# Docs-QA: hỏi trước, kiểm tra nguồn bằng một lần bấm

Nhánh `feat/tuan-docs-citation-review` bắt đầu từ bản ghép trên main
`50d43867e641ec5055e8165264fe8f62cb7879f8` (PR #17). Thay đổi dành cho
lần thử tiếp theo; bản demo và workspace nghiệm thu cũ được giữ riêng.

- Ô hỏi và nút gửi nằm trước mục **Cấu hình thử nghiệm**, thu gọn mặc định.
  Cách nhận phản hồi, retriever, history và stream nằm trong mục này.
- Citation như `[S1]`, `[S2]`, `[S1, S2]` mở đúng đoạn nguồn ngay dưới
  câu trả lời. Thao tác dùng fragment trong trang, không gửi lại câu hỏi.
- Alias theo vị trí evidence của generator, không theo thứ tự danh sách
  citation. Nguồn chưa được backend xác nhận và số trong ngoặc như `[30]`
  không trở thành liên kết. Nội dung nguồn được escape trước khi hiển thị.

## Thử trên bản ghép

Chạy API với cấu hình demo R7 + `qwen2.5:3b` + `v2_checked` và assets đã có.
Chạy UI từ nhánh này với `PYTHONPATH` trỏ tới `src` của cùng nhánh, đặt
`SUPPORTLENS_API` trỏ tới API đó. Không thay prompt, model, ngưỡng hoặc deadline.

1. Mở Docs-QA, kiểm tra ô hỏi và nút gửi xuất hiện trước cấu hình.
2. Mở **Cấu hình thử nghiệm**, chọn **API thật → R7**, bật stream rồi thu gọn.
3. Dùng ca D01 trong `configs/app_smoke_cases.json`: lượt trước
   `I was convicted by the Traffic Violations Bureau.`, sau đó hỏi
   `How long do I have to appeal a TVB ticket conviction?`.
4. Khi có câu trả lời, bấm `[S1]`. Đoạn **Appeal a TVB ticket conviction**
   chứa `within 30 days of the date of conviction` phải mở ngay bên dưới.
5. Bấm **Hội thoại mới**: câu hỏi, kết quả và đoạn nguồn đã mở phải được xóa.

## Kết quả local ngày 30/11/2026

- **66 test UI/citation/stream pass**. Sau thay đổi trình bày nguồn, kiểm tra
  lại 43 test citation/UI pass. Có một cảnh báo deprecation Starlette/AnyIO.
- Chrome chạy ẩn đã thao tác trên Streamlit thật tại cổng **8513**, gọi API
  cổng **8013**, R7 và Ollama thật; không chèn response giả vào trình duyệt.
- Câu kháng nghị nhận `answer`, `cache_status=miss`, trích
  `74cfc6a09fd8fd1c2288`; bấm `[S1]` mở đúng đoạn. Nhật ký API không tăng
  khi bấm citation. [JSON kiểm tra](../runs/docs_qa/ui_citations/verification.json).
- Lượt thử đầu khi model cần nạp lại hết deadline 30 giây và hiện fallback.
  Sau đó lượt có ngữ cảnh TVB trả lời trong khoảng 10,06 giây. Không tăng
  deadline để ép ca thử pass. Đây là kiểm tra UI, không phải benchmark.
- `computer-use` không khởi tạo được (`failed to write kernel assets`);
  kiểm tra trình duyệt dùng Chrome DevTools và đã xem ảnh chụp thực tế.

![Ô hỏi trước cấu hình](images/docs-qa-question-first.png)

![Bấm citation mở căn cứ của câu trả lời](images/docs-qa-citation-open.png)
