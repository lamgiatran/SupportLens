"""SupportLens UI: real API responses and local stream demos stay separate."""

import os

import streamlit as st

from supportlens.ui_client import fetch_health, request_assist
from supportlens.ui_citations import link_answer, source_panels
from supportlens.ui_mock import advance_mock, cancel_mock, start_mock
from supportlens.ui_stream import start_assist_stream


st.set_page_config(page_title="SupportLens · Không gian hỗ trợ", page_icon="📖", layout="wide")
st.markdown("""
<style>
:root { --sl-ink: #18333d; --sl-teal: #14796e; }
.stApp { background: #f5f7f6; color: #18333d; }
[data-testid="stSidebar"] { background: #eaf0ed; border-right: 1px solid #d9e3de; }
.block-container { max-width: 1160px; padding-top: 2.4rem; padding-bottom: 3rem; }
h1, h2, h3 { color: var(--sl-ink); letter-spacing: -.035em; }
h1 { font-size: 2.65rem !important; }
[data-testid="stMetric"] { background: white; border: 1px solid #dce5e0;
    border-radius: 12px; padding: 14px 18px; }
[data-testid="stMetricValue"] { font-size: 1.55rem; color: var(--sl-ink); }
[data-testid="stExpander"] { background: white; border-radius: 10px; }
.sl-wordmark { font-size: 1.65rem; font-weight: 750; color: #18333d; letter-spacing: -.06em; }
.sl-kicker { color: #14796e; font-size: .74rem; font-weight: 700; letter-spacing: .16em;
    text-transform: uppercase; margin-bottom: .5rem; }
.sl-empty { padding: 2rem; border: 1px dashed #b8cbc1; border-radius: 14px;
    color: #50675d; background: #eef3ef; margin-top: 1rem; }
.stButton > button[kind="primary"] { background: #14796e; border-color: #14796e; }
.sl-citation-source { display: none; background: #fff; border: 1px solid #b8cbc1;
    border-left: 4px solid #14796e; border-radius: 10px; padding: 1rem 1.25rem;
    scroll-margin-top: 5rem; }
.sl-citation-source:target { display: block; }
.sl-citation-source:focus { outline: 2px solid #14796e; outline-offset: 2px; }
.sl-citation-source h3 { font-size: 1.05rem; margin-top: 0; }
.sl-citation-source .sl-source-passage { white-space: pre-wrap; margin: .75rem 0;
    border-left: 2px solid #dce5e0; padding-left: .75rem; }
.stApp .sl-source-passage, .stApp .sl-source-passage p {
    color: #18333d; font-size: 1rem; line-height: 1.65; }
.sl-citation-source .sl-source-meta { color: #50675d; font-size: .8rem; overflow-wrap: anywhere; }
</style>
""", unsafe_allow_html=True)

API_URL = os.environ.get("SUPPORTLENS_API", "http://127.0.0.1:8000").rstrip("/")
MODES = {"docs_qa": "Hỏi tài liệu", "banking_triage": "Yêu cầu ngân hàng"}
RETRIEVERS = {"R1": "BM25 · Từ khóa", "R2": "Dense · Ngữ nghĩa", "R3": "Hybrid · Kết hợp",
              "R7": "Xếp hạng đoạn theo hội thoại"}


@st.cache_data(ttl=10, show_spinner=False)
def capabilities(url):
    return fetch_health(url)


def new_conversation(mode):
    stop_real_stream()
    st.session_state.conversations[mode] = {"history": [], "records": [], "latest": None}
    st.session_state.question_drafts[mode] = ""
    st.session_state[f"question_{mode}"] = ""
    st.session_state.mock_stream = None


def stop_real_stream():
    stream = st.session_state.get("assist_stream")
    if stream is not None:
        stream.cancel()
    st.session_state.assist_stream = None


def save_result(mode, payload, value, error, *, cancelled=False, first_content_ms=None):
    conversation = st.session_state.conversations[mode]
    record = {"question": payload["question"], "value": value, "error": error, "payload": payload,
              "cancelled": cancelled, "first_content_ms": first_content_ms}
    conversation["latest"] = record
    conversation["records"] = (conversation["records"] + [record])[-20:]
    if value is not None:
        conversation["history"].append({"role": "user", "content": payload["question"]})
        if value.decision == "answer" and value.answer:
            conversation["history"].append({"role": "assistant", "content": value.answer[:12000]})
        conversation["history"] = conversation["history"][-40:]


def save_question(mode):
    # Widget keys are removed when their mode is not rendered. Keep drafts in
    # non-widget session state so switching modes does not discard input.
    st.session_state.question_drafts[mode] = st.session_state[f"question_{mode}"]


def question_input(mode):
    key = f"question_{mode}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.question_drafts[mode]
    return st.text_area("Câu hỏi của bạn", key=key, max_chars=8000, height=110,
                        on_change=save_question, args=(mode,),
                        placeholder="Bạn muốn tìm thông tin gì trong tài liệu?" if mode == "docs_qa"
                        else "My card payment was declined.")


def handoff_reason(reason):
    # Only translate reasons defined by the backend. Preserve unknown reasons
    # rather than guessing why a model handed a request off.
    messages = {
        "low_confidence_handoff":
            "Model chưa đủ tin cậy để tự xử lý yêu cầu; cần người hỗ trợ kiểm tra.",
        "retrieval_below_dev_threshold":
            "Các đoạn tài liệu tìm được chưa đủ bằng chứng để hệ thống trả lời tự động.",
        "generator_insufficient_evidence":
            "Model chưa có đủ bằng chứng để trả lời; cần người hỗ trợ kiểm tra.",
        "retrieval_only_generator_not_loaded": "Chức năng tạo câu trả lời chưa được bật.",
        "retrieval_only_generator_not_ready": "Model tạo câu trả lời chưa sẵn sàng.",
        "generator_timeout_fallback_to_evidence": "Model hết thời gian trả lời; chỉ hiển thị tài liệu tìm được.",
        "generator_error_fallback_to_evidence": "Có lỗi khi tạo câu trả lời; chỉ hiển thị tài liệu tìm được.",
        "generator_no_citation_fallback_to_evidence": "Câu trả lời không có trích dẫn; chỉ hiển thị tài liệu tìm được.",
        "generator_invalid_citation_fallback_to_evidence": "Câu trả lời có trích dẫn không hợp lệ; chỉ hiển thị tài liệu tìm được.",
        "generator_empty_fallback_to_evidence": "Model không trả nội dung; chỉ hiển thị tài liệu tìm được.",
        "generator_cancelled_fallback_to_evidence": "Lượt tạo câu trả lời đã dừng; chỉ hiển thị tài liệu tìm được.",
        "mock_development_only_no_real_prediction":
            "Đây là bản thử nghiệm bằng dữ liệu giả lập, chưa có dự đoán từ model thật.",
    }
    code = reason.partition(";")[0].strip()
    return messages.get(code, reason.strip() or "Dịch vụ chưa cung cấp lý do cụ thể.")


def source_summary(value):
    cited = set(value.citations) if value.decision == "answer" else set()
    sources = [item for item in value.evidence if not cited or item.evidence_id in cited]
    return "; ".join(f"{item.title} ({item.evidence_id})" for item in sources)


def render_sources(value, *, inline_preview=False):
    if value.mode != "docs_qa":
        return
    render_source_list(value.evidence, value.citations if value.decision == "answer" else [],
                       expand_cited=not inline_preview)


def render_source_list(evidence, citations=(), *, expand_cited=True):
    st.subheader("Nguồn tài liệu")
    if not evidence:
        st.info("Không có đoạn tài liệu nguồn cho yêu cầu này.")
        return
    cited = set(citations)
    if cited:
        st.caption("Nguồn trích dẫn: " + "; ".join(
            f"{item.title} ({item.evidence_id})" for item in evidence if item.evidence_id in cited))
    else:
        st.caption("Các đoạn dưới đây là kết quả truy xuất, chưa được dùng làm nguồn cho một câu trả lời hoàn chỉnh.")
    for index, item in enumerate(evidence, 1):
        usage = "Được trích dẫn" if item.evidence_id in cited else "Chỉ truy xuất"
        with st.expander(f"{index:02d} · {item.title} · {usage}",
                         expanded=expand_cited and (index == 1 or item.evidence_id in cited)):
            unit = "Đoạn văn" if item.unit == "chunk" else "Tài liệu"
            st.caption(f"Lĩnh vực: {item.domain} · Loại nguồn: {unit}")
            st.write(item.text)
            st.caption(f"Mã tài liệu: {item.doc_id} · Mã nguồn: {item.evidence_id}")
            st.caption(f"Điểm truy xuất: {item.score:.3f} · Điểm này không phải xác suất câu trả lời đúng.")


def render_response(value):
    links = []
    if value.decision == "retrieved":
        st.info("Đã tìm thấy tài liệu liên quan. " + handoff_reason(value.reason))
    elif value.decision == "handoff":
        st.warning("Yêu cầu cần được chuyển cho người hỗ trợ.")
        st.write("Lý do chuyển người: " + handoff_reason(value.reason))
    elif value.decision == "accepted":
        st.success("Yêu cầu đã được nhận diện và chấp nhận xử lý.")
    else:
        st.success("Đã nhận câu trả lời có nguồn.")
    if value.predicted_intent:
        st.subheader("Nhóm đề xuất · Chưa chấp nhận" if value.decision == "handoff" else "Nhóm yêu cầu")
        st.write(value.predicted_intent)
    if value.mode == "banking_triage" and value.score is not None:
        st.caption(f"Điểm độ tin cậy ({value.score_method}): {value.score:.6f}")
    if value.decision == "answer" and value.answer:
        st.subheader("Câu trả lời")
        answer, links = link_answer(value.answer, value.evidence, value.citations, value.request_id)
        st.markdown(answer)
        if links:
            st.caption("Bấm mã trích dẫn trong câu trả lời để mở đoạn nguồn bên dưới.")
            st.markdown(source_panels(links), unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Thời gian API", f"{value.latency.total_ms:.1f} ms")
    b.metric("Đoạn tài liệu" if value.mode == "docs_qa" else "Quyết định",
             str(len(value.evidence)) if value.mode == "docs_qa" else
             ("Chấp nhận" if value.decision == "accepted" else "Chuyển hỗ trợ"))
    method = value.artifact_version.split("-", 1)[0]
    c.metric("Phương pháp", method if method in RETRIEVERS else value.score_method or "—")
    render_sources(value, inline_preview=bool(links))
    with st.expander("Chi tiết phản hồi API"):
        st.caption("Thông tin phục vụ đối chiếu và kiểm tra tích hợp.")
        st.json(value.model_dump())


if "conversations" not in st.session_state:
    st.session_state.conversations = {
        key: {"history": [], "records": [], "latest": None} for key in MODES
    }
if "mock_stream" not in st.session_state:
    st.session_state.mock_stream = None
if "question_drafts" not in st.session_state:
    st.session_state.question_drafts = {key: "" for key in MODES}
if "assist_stream" not in st.session_state:
    st.session_state.assist_stream = None

with st.sidebar:
    st.markdown('<div class="sl-wordmark">SupportLens<span style="color:#14796e">.</span></div>',
                unsafe_allow_html=True)
    st.caption("Tìm nguồn. Hiểu yêu cầu. Hỗ trợ đúng lúc.")
    st.divider()
    mode = st.radio("Không gian làm việc", list(MODES), format_func=MODES.get, key="mode")
    health, health_error = capabilities(API_URL)
    st.markdown("**Kết nối dịch vụ**")
    if health is None:
        st.warning("Chưa xác định được trạng thái API")
    else:
        st.success("Đã kết nối API")
        methods = ", ".join(health["docs_methods"]) or "chưa có"
        st.caption(f"Retriever sẵn sàng: {methods}")
        st.caption("Generator Docs-QA: " + ("sẵn sàng" if health.get("docs_generator_ready") else "chưa sẵn sàng"))
        st.caption("Banking: " + ("đã nạp model" if health["banking_model_ready"] else "chưa nạp model"))
        if health.get("banking_serving", {}).get("is_mock"):
            st.warning("Banking API đang dùng MOCK để thử serving; không phải model thật.")
    if st.button("Kiểm tra lại kết nối", use_container_width=True):
        capabilities.clear()
        st.rerun()
    st.divider()
    st.button("＋ Hội thoại mới", on_click=new_conversation, args=(mode,), use_container_width=True)
    st.caption("Xóa câu hỏi, kết quả và bản demo của chế độ đang chọn trong phiên này.")
    with st.expander("Địa chỉ API"):
        st.code(API_URL, language=None)
        st.caption("Cấu hình bằng biến SUPPORTLENS_API khi khởi động UI.")
        if health_error:
            st.text(health_error)

st.markdown('<div class="sl-kicker">Không gian hỗ trợ / ' +
            ("Docs-QA" if mode == "docs_qa" else "Banking") + '</div>', unsafe_allow_html=True)
st.title(MODES[mode])
st.write("Tra cứu tài liệu MultiDoc2Dial và xem các đoạn nguồn liên quan đến câu hỏi." if mode == "docs_qa"
         else "Nhận diện yêu cầu trong 50 nhóm ngân hàng được hỗ trợ hoặc chuyển người xử lý.")

conversation = st.session_state.conversations[mode]
question = question_input(mode) if mode == "docs_qa" else None
submit_slot = st.empty() if mode == "docs_qa" else None
configuration = st.expander("Cấu hình thử nghiệm", expanded=False) if mode == "docs_qa" else st.container()
retriever = "R1"
score_method = "H1"
use_stream = False
with configuration:
    transport = st.radio("Cách nhận phản hồi", ["API thật", "Mock stream · Demo"], horizontal=True,
                         key="transport")
    context = (mode, transport)
    if st.session_state.get("active_context") != context:
        stop_real_stream()
        st.session_state.mock_stream = None
        st.session_state.active_context = context
    is_mock = transport != "API thật"
    if not is_mock:
        if mode == "docs_qa":
            available = health["docs_methods"] if health else None
            methods = dict(RETRIEVERS)
            if not available or "R7" not in available:
                methods.pop("R7")

            def method_label(method):
                suffix = " · chưa nạp" if available is not None and method not in available else ""
                return f"{method} - {methods[method]}{suffix}"

            retriever = st.selectbox("Cách tìm tài liệu", list(methods),
                                     format_func=method_label, key="retriever")
            if available is not None and retriever not in available:
                st.warning(f"{retriever} chưa sẵn sàng. Chọn retriever đã nạp hoặc chuẩn bị encoder theo RUN_DENSE.md.")
            use_history = st.checkbox("Gửi ngữ cảnh hội thoại trước đó", value=True, key="use_history")
            use_stream = st.checkbox("Nhận câu trả lời theo stream", value=True, key="stream_docs")
            st.caption("Lịch sử được giữ riêng trong phiên trình duyệt; API nhận tối đa 40 tin nhắn gần nhất.")
        else:
            banking_methods = health.get("banking_methods", ["H1"]) if health else []
            score_method = st.selectbox("Phương pháp độ tin cậy", banking_methods or ["H1"],
                                        disabled=not banking_methods, key="score_method")
            use_history = False
            st.caption("Banking phân loại câu hỏi hiện tại, không dùng lịch sử hội thoại.")
            if health is not None and not health["banking_model_ready"]:
                st.info("Model Banking chưa được nạp. Gửi yêu cầu sẽ nhận thông báo thiếu model từ API; "
                        "bạn cũng có thể chuyển sang Mock stream để thử giao diện.")
    else:
        use_history = False
        st.warning("DEMO GIẢ LẬP · Không gọi API/model. Nội dung mẫu không phải câu trả lời hay dự đoán thật.")
        scenario_label = st.selectbox("Kịch bản thử stream", ["Hoàn thành", "Lỗi giữa chừng"])
        st.caption("Stream chạy dần từng phần. Dùng nút Hủy stream để thử dừng giữa chừng.")

if mode != "docs_qa":
    question = question_input(mode)
running = st.session_state.mock_stream is not None and st.session_state.mock_stream.status == "running"
running = running or (st.session_state.assist_stream is not None
                      and st.session_state.assist_stream.snapshot().status == "running")
unavailable = (not is_mock and mode == "docs_qa" and health is not None
               and retriever not in health["docs_methods"])
submitted = (submit_slot if submit_slot is not None else st).button(
    "Chạy mock stream" if is_mock else "Gửi câu hỏi", type="primary", disabled=running or unavailable)

if submitted and not question.strip():
    st.warning("Nhập câu hỏi trước khi gửi.")

if submitted and question.strip():
    if is_mock:
        st.session_state.mock_stream = start_mock(mode, question.strip(),
                                                  "complete" if scenario_label == "Hoàn thành" else "error")
        st.rerun()  # Enable the fragment timer and disable submit while streaming.
    else:
        payload = {"mode": mode, "question": question.strip(),
                   "history": conversation["history"][-40:] if use_history else []}
        if mode == "docs_qa":
            payload.update(corpus_id="multidoc2dial", retriever=retriever)
        else:
            payload.update(model_scope="handoff50", score_method=score_method)
        conversation["latest"] = None
        if use_stream:
            stop_real_stream()
            st.session_state.assist_stream = start_assist_stream(API_URL, payload)
            st.rerun()
        else:
            with st.spinner("Đang tìm tài liệu…" if mode == "docs_qa" else "Đang phân loại yêu cầu…"):
                value, error = request_assist(API_URL, payload)
            save_result(mode, payload, value, error)

st.divider()
if is_mock:
    current = st.session_state.mock_stream

    @st.fragment(run_every=0.2 if current is not None and current.status == "running" else None)
    def stream_panel():
        stream = st.session_state.mock_stream
        if stream is None:
            st.info("Nhập câu hỏi và chạy demo để thử cách nội dung xuất hiện dần.")
            return
        if stream.status == "running":
            stream = advance_mock(stream)
            st.session_state.mock_stream = stream
            if stream.status != "running":
                st.rerun()  # Stop timer and re-enable submit on completion/error.
        st.subheader("Phản hồi giả lập")
        st.caption("MOCK · Dữ liệu mẫu trong trình duyệt, không có độ trễ hay nguồn từ model thật.")
        st.text(stream.visible + (" ▍" if stream.status == "running" else ""))
        st.progress(stream.cursor / len(stream.text))
        if stream.status == "running":
            if st.button("Hủy stream"):
                st.session_state.mock_stream = cancel_mock(stream)
                st.rerun()
        elif stream.status == "complete":
            st.success("Mock stream đã hoàn thành.")
        elif stream.status == "error":
            st.error("Lỗi giả lập giữa chừng. Nội dung trên chưa hoàn tất; bạn có thể chạy lại.")
        else:
            st.warning("Đã hủy mock stream. Nội dung tạm đã được xóa.")
        st.caption(f"Sự kiện demo hiện tại: {stream.event}")

    stream_panel()
elif st.session_state.assist_stream is not None:
    @st.fragment(run_every=0.2)
    def assist_stream_panel():
        stream = st.session_state.assist_stream
        if stream is None:
            return
        snapshot = stream.snapshot()
        if snapshot.status != "running":
            # Only this active handle may commit into the current conversation.
            if st.session_state.assist_stream is stream:
                cancelled = snapshot.status == "cancelled"
                error = "Đã hủy stream. Nội dung tạm đã được xóa." if cancelled else snapshot.error
                save_result(mode, stream.payload, snapshot.response, error, cancelled=cancelled,
                            first_content_ms=snapshot.first_content_ms)
                st.session_state.assist_stream = None
            st.rerun()
        st.subheader("Đang nhận phản hồi")
        st.write(stream.payload["question"])
        st.caption("Nội dung đang tạo là bản tạm; kết quả sẽ được chốt khi API hoàn tất.")
        if snapshot.text:
            st.text(snapshot.text + " ▍")
        else:
            st.info("Đang chờ nội dung từ API…")
        if st.button("Hủy stream", key="cancel_assist_stream"):
            stream.cancel()
            st.rerun()
        if snapshot.request_id is not None:
            render_source_list(snapshot.evidence)

    assist_stream_panel()
else:
    latest = conversation["latest"]
    if latest is None:
        st.markdown('<div class="sl-empty"><strong>Bắt đầu từ một câu hỏi.</strong><br>'
                    'Kết quả sẽ xuất hiện ở đây sau khi bạn gửi yêu cầu.</div>', unsafe_allow_html=True)
    else:
        st.subheader("Kết quả mới nhất")
        st.write(latest["question"])
        if latest["error"]:
            if latest.get("cancelled"):
                st.warning(latest["error"])
            else:
                st.error("Chưa nhận được kết quả. Nội dung tạm đã được xóa; kiểm tra dịch vụ rồi thử lại.")
                with st.expander("Chi tiết lỗi"):
                    st.text(latest["error"])
        else:
            render_response(latest["value"])
            if latest.get("first_content_ms") is not None:
                st.caption(f"Nhận nội dung đầu (client): {latest['first_content_ms']:.1f} ms · Không phải TTFT đo ở trình duyệt.")
        with st.expander("Request đã gửi"):
            st.json(latest["payload"])
    if len(conversation["records"]) > 1:
        with st.expander(f"Lịch sử phiên · {len(conversation['records']) - 1} yêu cầu trước"):
            for record in reversed(conversation["records"][:-1]):
                st.markdown("**Câu hỏi trước**")
                st.write(record["question"])
                if record["error"]:
                    st.caption("Yêu cầu không thành công.")
                else:
                    value = record["value"]
                    if value.decision == "answer" and value.answer:
                        st.write(value.answer)
                    if value.decision == "handoff":
                        st.caption("Lý do chuyển người: " + handoff_reason(value.reason))
                    if value.evidence:
                        label = "Nguồn trích dẫn" if value.decision == "answer" and value.citations else "Nguồn truy xuất"
                        st.caption(label + ": " + source_summary(value))
                    st.caption(f"{value.decision} · {len(value.evidence)} đoạn tài liệu · "
                               f"{value.latency.total_ms:.1f} ms")
                st.divider()

st.caption("SupportLens · Docs-QA / Handoff-50 · Phiên làm việc local")
