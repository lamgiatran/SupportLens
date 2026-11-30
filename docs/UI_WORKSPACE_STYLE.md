# SupportLens — giao diện workspace

Nhánh `feat/tuan-ui-workspace`, phát triển từ `b2e0d6d` của PR #18. Tham khảo
[Dashboard Sidebar của Arun Dass trên 21st.dev](https://21st.dev/@arunjdass/components/dashboard-sidebar),
theo lựa chọn của Tuấn: trắng ngà, xám than, sidebar gọn và ít trang trí.

Phiên làm việc không có plugin 21st khả dụng; mẫu được tìm trên website công khai.
Giao diện được viết lại bằng CSS cho Streamlit hiện tại, không sao chép mã React của mẫu
và không thêm thư viện giao diện.

## Thay đổi

- Sidebar rộng 248 px trên desktop, ưu tiên điều hướng và nút hội thoại mới.
- Nền `#fbfaf7`, sidebar `#f1f0eb`, chữ và nút chính `#292c27`.
- Tiêu đề nhỏ hơn, bỏ emoji và các thẻ thống kê trang trí ở màn kết quả.
- Giữ ô hỏi trước cấu hình; thu trạng thái dịch vụ và số liệu API vào mục mở rộng.
- [S1] tiếp tục mở đúng đoạn nguồn ngay dưới câu trả lời. Đoạn dài có vùng cuộn.
- Màn hình hẹp có sidebar thu gọn và khoảng cách tránh thanh công cụ phía trên.
- Toàn bộ nhãn, thông báo, nguồn trích dẫn và nội dung demo trên giao diện đã chuyển sang tiếng Anh.

## Kiểm tra ngày 30/11/2026

`tests/test_ui_workflow.py`, `tests/test_ui_stream.py` và `tests/test_ui_citations.py`:
**66 passed**, 1 cảnh báo deprecation của Starlette/AnyIO.

Kiểm tra bằng Chrome headless thật, UI cổng 8515 gọi API bản ghép cổng 8014
(commit `88ae0d6652493ede110ccbe96d42def584a16c24`):

- Docs-QA/R7: câu hỏi `How long do I have to appeal a TVB ticket conviction?`
  nhận câu trả lời chứa “30 days”. Lần kiểm tra UI dùng kết quả **cache hit của API thật**;
  đây không phải phép đo tốc độ hoặc một lần sinh mới từ model.
- [S1] mở nguồn chứa “within 30 days”, không phát sinh POST mới.
- Thống kê API được thu gọn mặc định; hội thoại mới xóa câu hỏi và nguồn cũ.
- Banking H1 `handoff50-pkgc-h1-v1`: `card_linking` được chấp nhận;
  `card_payment_wrong_exchange_rate` chuyển người, hiện lý do độ tin cậy thấp.
- Viewport 390 × 844: không tràn ngang, sidebar đóng được.

Kết quả chi tiết: [verification.json](../runs/docs_qa/ui_workspace/verification.json).
Bộ kiểm tra state/stream dùng API kiểm soát trong test; lần chạy trình duyệt này tập trung
vào bố cục, nguồn, reset và hai kết quả Banking. Không nghiệm thu lại việc hủy job của backend.

## Xem lại trên máy

Mở [UI local](http://127.0.0.1:8515) khi hai tiến trình local còn chạy.
Trong **Experimental settings**, chọn **Live API** và **R7** để thử câu hỏi hạn kháng nghị.
Bấm **[S1]** để đối chiếu căn cứ, rồi **＋ New conversation** để kiểm tra reset.

Lệnh chạy lại UI với backend tương ứng đang hoạt động:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:SUPPORTLENS_API = 'http://127.0.0.1:8014'
../SupportLens/.venv/Scripts/python.exe -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8515 --server.headless true
```

Chạy từ thư mục worktree `SupportLens-ui-workspace`. Giao diện dùng API hiện có;
không thay đổi mã API, model, stream hoặc ánh xạ trích dẫn so với PR #18.

## Ảnh từ trình duyệt

![Màn hỏi tài liệu](images/ui-workspace/question-first.png)

![Câu trả lời và đoạn nguồn S1](images/ui-workspace/appeal-citation.png)

![Banking chuyển người và lý do](images/ui-workspace/banking-handoff.png)

![Viewport 390 px](images/ui-workspace/mobile-workspace.png)
