# SupportLens · Kết quả Docs-QA

**CO3085 – Xử lý ngôn ngữ tự nhiên · Học kỳ 261 · CC01**

Trần Gia Lâm · Đánh giá ngày 29/11/2026

## 1. Mục tiêu và thiết kế thực nghiệm

Một người dùng có thể hỏi tiếp “vậy phải nộp ở đâu?” sau khi đã nêu tên thủ tục. SupportLens cần xác định đúng đoạn tài liệu từ hội thoại, đưa đoạn đó vào ngữ cảnh của bộ sinh và gắn nguồn cho câu trả lời. Thực nghiệm đo riêng khả năng tìm đoạn và khả năng sử dụng nguồn khi trả lời.

Trên MultiDoc2Dial, R1 xếp hạng bằng BM25. R3 kết hợp thứ hạng của BM25 và MiniLM bằng Reciprocal Rank Fusion. R7 khai thác câu hiện tại, hai lượt gần nhất và các đoạn liền kề trong cùng tài liệu. Mô hình 48 cây gradient boosting học từ 613.595 cặp lượt hỏi–đoạn văn thuộc 3.190 hội thoại public train. Ba phương pháp dùng chung danh mục đoạn văn. Câu hiện tại đứng đầu truy vấn để giữ được ý người dùng khi cần cắt bớt lịch sử.

Public validation được chia theo hội thoại và phân tầng theo miền. Nhóm dùng 2.213 lượt thuộc 329 hội thoại dev để chọn cấu hình và ngưỡng nhận. Trước khi chạy trên 332 hội thoại held-out, nhóm ghi lại phiên bản R7, ngưỡng 2,977716, prompt, model và cách lấy mẫu. Hit@3 strict là tỷ lệ câu có ít nhất một đoạn trong ba kết quả đầu bao phủ từ 50% một span bằng chứng chuẩn. Mức lenient tính mọi giao cắt với span. [Bản chốt trước đánh giá](https://github.com/lamgiatran/SupportLens/issues/14#issuecomment-7241987166)

## 2. Tìm bằng chứng trên 2.214 lượt held-out

| Phương pháp | Hit@3 strict | Hit@3 lenient | Hit@5 strict | MRR@10 strict |
|---|---:|---:|---:|---:|
| R1 · BM25 | 47,06% | 48,24% | 54,25% | 0,3945 |
| R3 · hybrid | 46,88% | 48,42% | 56,46% | 0,3947 |
| R7 · xếp hạng theo hội thoại | **56,55%** | **57,09%** | **65,27%** | **0,4743** |

R7 tìm trúng 1.252 lượt, R3 tìm trúng 1.038 lượt. Chênh lệch **+9,67 điểm phần trăm**, khoảng tin cậy 95% **từ +7,76 đến +11,54**, lấy mẫu lại theo hội thoại 2.000 lần với seed 42. R7 cải thiện ở cả bốn miền. Hit@3 đạt 61,50% ở DMV, 46,06% ở SSA, 62,61% ở Student Aid và 57,35% ở VA. SSA có tỷ lệ tìm trúng thấp nhất.

Với ngưỡng đã chọn trên dev, R7 nhận 1.546/2.214 lượt (69,83%). Trong nhóm được nhận, 546/1.546 lượt (35,32%) thiếu bằng chứng chuẩn ở top 3. Cùng tiêu chí này, R1 nhận 69,51% với 44,96% thiếu bằng chứng, R3 nhận 71,91% với 50,44% thiếu bằng chứng. Sai số theo ngưỡng ở đây mô tả khâu truy xuất. [Số liệu truy xuất](../runs/docs_qa/final_20261129/retrieval_metrics.json)

## 3. Trả lời qua API trên 40 hội thoại held-out

Nhóm lấy 10 hội thoại khác nhau ở mỗi miền bằng quy tắc băm mã câu đã chốt trước khi chấm. FastAPI chạy local với R7 và Ollama Qwen2.5-3B, chính sách `v2_checked`, tối đa ba đoạn, 600 token bằng chứng và 128 token đầu ra. Mỗi câu đi qua cùng đường xử lý với request thật. Năm đoạn API trả về và quyết định qua ngưỡng khớp với lượt đánh giá offline ở cả 40 trường hợp.

| Đầu ra | Số ca |
|---|---:|
| Chuyển người ngay từ ngưỡng truy xuất | 13/40 |
| Bộ sinh nhận ngữ cảnh và chạy thật | 27/40 |
| Bộ sinh yêu cầu chuyển người vì thiếu bằng chứng | 3/27 |
| Hiển thị câu trả lời có mã nguồn hợp lệ | 24/40 |
| Có bằng chứng chuẩn trong phần ngữ cảnh thực sự hiển thị cho bộ sinh | 13/27 |
| Có bằng chứng chuẩn trong ngữ cảnh của các câu đã trả lời | 12/24 |
| Nguồn được câu trả lời trích có chứa bằng chứng chuẩn trong phần hiển thị | **9/24** |

Tính trên toàn bộ 40 yêu cầu, 9/40 (22,5%) vừa nhận được câu trả lời vừa có nguồn trích chứa span chuẩn. Trong 24 câu đã trả lời, tỷ lệ này là 37,5%. Mười hai câu đã trả lời thiếu span chuẩn trong ngữ cảnh. Ba câu khác có span chuẩn trong ngữ cảnh nhưng trích đoạn khác. Một tài liệu có thể diễn đạt cùng nội dung ở vị trí khác, nên chấm độ đúng của mọi phát biểu và mức độ đáp ứng câu hỏi vẫn cần người đọc độc lập. Phiếu chấm A/B của Hưng thuộc mẫu dev 32 hội thoại.

Máy đo dùng Intel Core i9-14900HX, NVIDIA GeForce RTX 4080 Laptop GPU và Ollama 0.40.19. Bộ sinh mất 7,16 giây để khởi động và chạy làm nóng. Sau bước này, p95 thời gian xử lý trong API là 0,797 giây trên 40 yêu cầu, gồm cả các ca chuyển người. Với 24 câu được trả lời, p95 từ lúc bắt đầu bộ sinh đến phần chữ được phép hiển thị là 0,823 giây. Bộ sinh đợi kiểm tra mã trích dẫn rồi mới trả chữ. Hai phân vị dùng hai tập mẫu khác nhau. Có 27 lượt sinh trực tiếp, không có lượt phát lại. [Số liệu API](../runs/docs_qa/final_20261129/answers_metrics.json) · [Đối chiếu API với offline](../runs/docs_qa/final_20261129/verification.json)

## 4. Kiểm tra ứng dụng local với giao diện stream của Tuấn

Lâm lấy commit `3857ee9` từ nhánh `feat/tuan-docs-stream` của Tuấn và ghép cục bộ với Docs-QA `9f3d581`, Banking `08672c1` và Course-77 `b8499ca`. Bản đã thử mang mã `1582d7a`, Git tree `5d9110b2d7a76bcd146eed0724b3b07795a0de8c`. Toàn bộ 202 test của bản tích hợp chạy đạt. [Mã UI của Tuấn](https://github.com/lamgiatran/SupportLens/commit/3857ee9fe322d61f2fdbde08867b9eb891ac86cb)

Bộ 40 kịch bản được soạn riêng trước khi chạy thử. Nhật ký HTTP xác nhận cả 20 ca Docs-QA đi từ Streamlit AppTest qua `POST /v1/assist/stream` đến R7. Cả 12 ca Banking qua `POST /v1/assist` đến H1. Hai ca rỗng và quá dài gửi HTTP trực tiếp, sáu ca còn lại tái tạo lỗi hoặc trạng thái vận hành có kiểm soát. Với Docs-QA, tài liệu kỳ vọng được ghi trước cho từng tình huống.

| Tình huống | Đạt | Tiêu chí |
|---|---:|---|
| Docs-QA có nguồn và lịch sử | 11/16 | Trả lời và trích tài liệu đã chỉ định |
| Docs-QA thiếu thông tin có kiểm soát | 4/4 | Chuyển người, không đưa ra câu trả lời |
| Banking trong phạm vi | 4/6 | Nhận và dự đoán đúng ý định |
| Banking ngoài 50 ý định, cùng miền ngân hàng | 3/4 | Chuyển người |
| Banking ngoài miền ngân hàng | 2/2 | Chuyển người |
| Vận hành | 8/8 | Kiểm tra đầu vào, timeout, thiếu model, trích dẫn, log, đổi chế độ và khởi động lại |

Tổng cộng **32/40** tình huống đáp ứng tiêu chí. Trong năm ca Docs-QA còn lại, bốn ca trích tài liệu khác với tài liệu chỉ định. Ví dụ D11 trích một trang khác về sửa thông tin FAFSA. Ca D03 tìm được tài liệu nhưng bộ sinh thiếu mã trích dẫn, nên ứng dụng chỉ hiện bằng chứng. Với Banking, B01 và B04 bị chuyển dù dự đoán đúng ý định, còn B09 hỏi đóng tài khoản bị nhận nhầm thành hủy chuyển tiền. Cùng tám ca này đã trượt khi thử giao diện HTTP JSON trước đó. [Lượt chạy UI stream](../runs/docs_qa/final_20261129/smoke_stream_metrics.json) · [Lượt chạy UI JSON](../runs/docs_qa/final_20261129/smoke_preflight_metrics.json)

Ngoài 40 kịch bản, hai ca mẫu H1 của Cầu trong gói model đều khớp qua UI về quyết định, nhãn, lý do, phiên bản, phương pháp và điểm trong dung sai 0,00001. Một ca được nhận và một ca chuyển người. Trên cấu hình đã khóa, `v2_checked` giữ phần chữ cho đến khi kiểm tra trích dẫn xong. Endpoint stream có thể gửi nguồn trước đó. Việc quan sát giao diện bằng AppTest và kiểm tra đường đi HTTP chưa đo thời gian trình duyệt vẽ chữ.

## 5. Chạy lại

Chuẩn bị dữ liệu, cache MiniLM và Ollama theo [hướng dẫn dense](RUN_DENSE.md) và [hướng dẫn generator](RUN_GENERATION.md). Chạy các lệnh từ gốc checkout với một thư mục đầu ra mới cho từng lần. Dùng `--data` nếu dữ liệu được lưu ở thư mục khác.

```powershell
python scripts/eval_docs_final.py --split dev --stage retrieval --out runs/final-private/dev_check
python scripts/eval_docs_final.py --split heldout --stage retrieval --out runs/final-private/final_retrieval
python scripts/eval_docs_final.py --split heldout --stage answers --out runs/final-private/final_answers
```

Bước dev tự đối chiếu bốn chỉ số strict của cả ba phương pháp với bản đã công bố. Bước held-out chỉ nạp model và ngưỡng đã khóa. Để tái lập bản ứng dụng đã thử trong một checkout riêng, bắt đầu từ `9f3d581`, lần lượt ghép `08672c1`, `b8499ca` và `3857ee9`, rồi đối chiếu Git tree với mã ở mục 4. Từ checkout có bộ đánh giá, trỏ `--app-root` đến thư mục ứng dụng đó và `--data` đến dữ liệu đã chuẩn bị. Python cần các extra `dev,ui,banking`. Kết quả từng ca nằm trong `smoke_metrics.json`.

```powershell
python scripts/smoke_final_app.py --app-root ../SupportLens-demo --data data --docs-transport stream --out runs/final-private/app_check
```
