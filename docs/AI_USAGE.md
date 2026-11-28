# Ghi nhận trợ lý AI

## Tuấn — UI stream và nghiệm thu H1 — 28/11/2026

Codex hỗ trợ state/reset, nguồn/lý do chuyển người, khai báo phương pháp
Banking đang nạp và nối UI vào NDJSON của PR #5. Worker HTTP tách khỏi UI;
chữ tạm chỉ được chốt theo `done.response`, hủy/reset/đổi mode đóng kết nối
và bỏ phản hồi đến muộn. Test dùng stream có điều khiển; số liệu chạy thật
được lưu riêng ở các file verification, không suy từ kết quả mock.
Encoder/head/ngưỡng Banking của Cầu và generator/prompt của Lâm được dùng
theo artifact/config bàn giao. Các thay đổi đang ở nhánh riêng của Tuấn.

## Gói B Docs-QA generator — 24/11/2026

Claude (Anthropic) hỗ trợ viết adapter generator Ollama (kiểm tra nguồn trích,
cache, deadline, huỷ stream), nối vào API (`decision="answer"`, endpoint
`/v1/assist/stream`), test với Ollama giả lập, script đo dev và hướng dẫn
RUN_GENERATION.md. Lâm chọn phạm vi, review code và chạy với model thật; số đo
generation chỉ lấy từ lần chạy thật trên máy demo, không có số nào được điền sẵn.

Codex hỗ trợ Lâm sửa cache phát lại từ đĩa, deadline khi stream dừng nhả token
và phép chấm phần bằng chứng thực sự hiện trong prompt. Ba cấu hình được chạy
lại trên 50 câu dev với Ollama local. Bài kiểm tra khởi động lại dùng hai tiến
trình API độc lập.

## T-01 Banking serving và hướng dẫn demo — 21/11/2026

Codex hỗ trợ triển khai lifecycle nạp/warm-up Banking, khóa khởi tạo encoder,
readiness/503, timing/log, model giả lập có nhãn rõ ràng, test offline và script
đối chiếu standalone/API. Codex cũng hỗ trợ viết hướng dẫn chạy ba demo UI và
chuyển từ mock sang pipeline thật của Cầu. Chưa dùng model H1 thật để nghiệm thu;
model, encoder/head, ngưỡng và kết quả thực nghiệm vẫn do Cầu bàn giao.
