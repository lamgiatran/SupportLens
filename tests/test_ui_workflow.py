"""Exercise actual UI state transitions; no network/model dependency required."""

from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from supportlens.ui_client import fetch_health, request_assist
from supportlens.ui_mock import advance_mock, cancel_mock, start_mock


def test_mock_stream_terminal_states_do_not_resume():
    stream = start_mock("docs_qa", "insurance?", "complete")
    first = advance_mock(stream)
    assert 0 < len(first.visible) < len(stream.text)
    cancelled = cancel_mock(first)
    assert cancelled.status == "cancelled" and cancelled.event == "cancelled"
    assert cancelled.visible == ""
    assert advance_mock(cancelled) == cancelled
    done = advance_mock(stream, len(stream.text))
    assert done.status == "complete" and done.visible == stream.text
    assert advance_mock(done) == cancel_mock(done) == done
    error = start_mock("banking_triage", "card?", "error")
    while error.status == "running":
        error = advance_mock(error)
    assert error.status == error.event == "error"
    assert 0 < error.cursor < len(error.text)
    assert advance_mock(error) == error


@pytest.mark.parametrize("body", [b"<html>Bad gateway</html>", b"[]", b'{"docs_methods": [1]}'])
def test_health_handles_non_json_and_wrong_shape(monkeypatch, body):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, content=body, request=httpx.Request("GET", "http://test/health")))
    value, error = fetch_health("http://test")
    assert value is None and error


@pytest.mark.parametrize("serving", [None, [], "unexpected", 1, {},
                                     {"is_mock": "false"}, {"is_mock": 1}])
def test_health_rejects_malformed_banking_serving(monkeypatch, serving):
    payload = {"docs_methods": ["R1"], "banking_model_ready": False, "banking_serving": serving}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, json=payload, request=httpx.Request("GET", "http://test/health")))
    value, error = fetch_health("http://test")
    assert value is None and error


@pytest.mark.parametrize("serving", [None, [], "unexpected"])
def test_ui_handles_malformed_health_without_crashing(monkeypatch, serving):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    payload = {"docs_methods": ["R1"], "banking_model_ready": False, "banking_serving": serving}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, json=payload, request=httpx.Request("GET", "http://test/health")))
    st.cache_data.clear()
    try:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"))
        app.run(timeout=10)
        assert not app.exception
        assert any("Chưa xác định được trạng thái API" in warning.value for warning in app.warning)
        # The unavailable health response must not prevent local demo use.
        app.radio(key="transport").set_value("Mock stream · Demo").run()
        app.text_area[0].input("test mock").run()
        button(app, "Chạy mock stream").click().run()
        assert not app.exception and app.session_state["mock_stream"].status == "running"
    finally:
        st.cache_data.clear()


def test_assist_transport_errors_and_html_errors(monkeypatch):
    def offline(*a, **k):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(httpx, "post", offline)
    assert request_assist("http://test", {"mode": "docs_qa"})[0] is None
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(503, text="<html>Unavailable</html>"))
    value, error = request_assist("http://test", {"mode": "docs_qa"})
    assert value is None and "HTTP 503" in error


@pytest.fixture
def ui(monkeypatch, rows):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from fastapi.testclient import TestClient
    from supportlens.api import create_app
    from supportlens.retrieval import BM25Documents
    from supportlens.ui_client import parse_assist_response
    import supportlens.ui_client as client

    st.cache_data.clear()
    api = TestClient(create_app(BM25Documents(rows)))
    calls = []
    monkeypatch.setattr(client, "fetch_health", lambda url: (api.get("/health").json(), None))

    def assist(url, payload):
        calls.append(payload)
        return parse_assist_response(api.post("/v1/assist", json=payload))

    monkeypatch.setattr(client, "request_assist", assist)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"))
    app.run(timeout=10)
    assert not app.exception
    # Existing request/response checks intentionally exercise the JSON path.
    # Real stream lifecycle and UI behaviour have dedicated tests.
    app.checkbox(key="stream_docs").uncheck().run()
    yield app, calls
    st.cache_data.clear()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_docs_history_error_replacement_and_reset(ui):
    app, calls = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    assert not app.exception and app.metric[1].value == "3"
    app.text_area[0].input("second question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert calls[-1]["history"] == [{"role": "user", "content": "uniqueaddress"}]
    assert not any(t["role"] == "assistant" for t in calls[-1]["history"])
    # Switching to Banking must not leak Docs history/evidence into its request.
    app.radio(key="mode").set_value("banking_triage").run()
    app.text_area[0].input("card?").run()
    button(app, "Gửi câu hỏi").click().run()
    assert calls[-1]["history"] == [] and app.error
    assert not app.metric and not app.exception
    app.radio(key="mode").set_value("docs_qa").run()
    button(app, "＋ Hội thoại mới").click().run()
    state = app.session_state["conversations"]["docs_qa"]
    assert state == {"history": [], "records": [], "latest": None}
    assert app.text_area[0].value == "" and not app.metric


def test_failed_request_clears_current_result(ui, monkeypatch):
    import supportlens.ui_client as client
    app, _ = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    assert app.metric
    monkeypatch.setattr(client, "request_assist", lambda *a: (None, "HTTP 503: <html>Unavailable</html>"))
    app.text_area[0].input("new question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert app.error and not app.metric and not app.exception
    latest = app.session_state["conversations"]["docs_qa"]["latest"]
    assert latest["value"] is None and latest["question"] == "new question"


@pytest.mark.parametrize("scenario,status", [("Hoàn thành", "complete"), ("Lỗi giữa chừng", "error")])
def test_mock_ui_completion_error_cancel_and_reset(ui, scenario, status):
    app, calls = ui
    app.radio(key="transport").set_value("Mock stream · Demo").run()
    app.selectbox[0].set_value(scenario).run()
    app.text_area[0].input("test mock").run()
    button(app, "Chạy mock stream").click().run()
    assert app.session_state["mock_stream"].status == "running"
    button(app, "Hủy stream").click().run()
    assert app.session_state["mock_stream"].status == "cancelled"
    assert app.session_state["mock_stream"].visible == ""
    assert not any(text.value for text in app.text)
    button(app, "Chạy mock stream").click().run()
    stream = app.session_state["mock_stream"]
    app.session_state["mock_stream"] = replace(stream, cursor=len(stream.text) - 1
                                                if status == "complete" else len(stream.text) // 2)
    app.run()
    assert app.session_state["mock_stream"].status == status
    assert not app.exception and not calls
    assert app.session_state["conversations"]["docs_qa"]["history"] == []
    button(app, "＋ Hội thoại mới").click().run()
    assert app.session_state["mock_stream"] is None


def test_unloaded_retriever_is_explicit_and_not_submitted(ui):
    app, calls = ui
    app.selectbox(key="retriever").set_value("R2").run()
    app.text_area[0].input("question").run()
    assert button(app, "Gửi câu hỏi").disabled
    assert any("R2 chưa sẵn sàng" in w.value for w in app.warning)
    assert not calls and not app.exception


def test_docs_question_precedes_collapsed_experiment_configuration(ui):
    app, _ = ui
    configuration = next(item for item in app.expander if item.label == "Cấu hình thử nghiệm")
    assert not configuration.proto.expanded
    assert configuration.radio(key="transport").value == "API thật"
    assert configuration.checkbox(key="stream_docs").label == "Nhận câu trả lời theo stream"
    children = list(app.main.children.values())
    assert children.index(app.text_area[0]) < children.index(configuration)


def test_answer_citation_opens_the_matching_passage_and_reset_removes_targets(ui, monkeypatch):
    from supportlens.contracts import AssistResponse, Evidence, Latency
    import supportlens.ui_client as client
    app, _ = ui
    evidence = [Evidence(evidence_id="other", doc_id="other-doc", domain="dmv", title="Other",
                         text="A different passage.", score=1, unit="chunk"),
                Evidence(evidence_id="appeal", doc_id="appeal-doc", domain="dmv", title="Appeal a TVB ticket conviction",
                         text="You must file your appeal within 30 days of the date of conviction.",
                         score=2, unit="chunk")]
    value = AssistResponse(request_id="citation-test", mode="docs_qa", model_scope="multidoc2dial",
                           artifact_version="R7-test", decision="answer", reason="generated_with_verified_citations",
                           answer="You have 30 days [S2].", evidence=evidence, citations=["appeal"],
                           latency=Latency(total_ms=1))
    monkeypatch.setattr(client, "request_assist", lambda *a: (value, None))
    app.text_area[0].input("How long do I have to appeal a TVB ticket conviction?").run()
    button(app, "Gửi câu hỏi").click().run()
    answer = next(item.value for item in app.markdown if "You have 30 days" in item.value)
    panel = next(item.value for item in app.markdown if '<section id="source-' in item.value)
    target = answer.split("](#", 1)[1].split(")", 1)[0]
    assert f'id="{target}"' in panel and "within 30 days" in panel
    assert "A different passage" not in panel
    button(app, "＋ Hội thoại mới").click().run()
    assert not any('<section id="source-' in item.value for item in app.markdown)
    assert not app.exception


def test_blank_input_and_workspace_change_do_not_send_or_resume_mock(ui):
    app, calls = ui
    button(app, "Gửi câu hỏi").click().run()
    assert not calls and any("Nhập câu hỏi" in w.value for w in app.warning)
    app.radio(key="transport").set_value("Mock stream · Demo").run()
    app.text_area[0].input("demo").run()
    button(app, "Chạy mock stream").click().run()
    app.radio(key="mode").set_value("banking_triage").run()
    assert app.session_state["mock_stream"] is None
    assert not calls and not app.exception


def test_mode_switch_preserves_drafts_and_reset_only_clears_active_mode(ui):
    app, calls = ui
    app.text_area[0].input("Docs draft").run()
    app.radio(key="mode").set_value("banking_triage").run()
    assert app.text_area[0].value == ""
    app.text_area[0].input("Banking draft").run()
    app.radio(key="mode").set_value("docs_qa").run()
    assert app.text_area[0].value == "Docs draft"
    button(app, "＋ Hội thoại mới").click().run()
    assert app.text_area[0].value == ""
    app.radio(key="mode").set_value("banking_triage").run()
    assert app.text_area[0].value == "Banking draft"
    app.radio(key="mode").set_value("docs_qa").run()
    assert app.text_area[0].value == "" and not calls and not app.exception


def test_reset_during_mock_clears_stream_without_erasing_other_mode(ui):
    app, calls = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    saved_docs = app.session_state["conversations"]["docs_qa"].copy()
    app.radio(key="mode").set_value("banking_triage").run()
    app.radio(key="transport").set_value("Mock stream · Demo").run()
    app.text_area[0].input("card draft").run()
    button(app, "Chạy mock stream").click().run()
    assert app.session_state["mock_stream"].status == "running"
    button(app, "＋ Hội thoại mới").click().run()
    assert app.session_state["mock_stream"] is None
    assert app.text_area[0].value == ""
    assert app.session_state["conversations"]["banking_triage"] == {
        "history": [], "records": [], "latest": None}
    app.radio(key="mode").set_value("docs_qa").run()
    app.radio(key="transport").set_value("API thật").run()
    assert app.session_state["conversations"]["docs_qa"] == saved_docs
    assert app.metric and len(calls) == 1 and not app.exception


@pytest.mark.parametrize("decision", ["retrieved", "handoff"])
def test_non_answer_text_is_not_displayed_or_saved_as_assistant(ui, monkeypatch, decision):
    import supportlens.ui_client as client
    app, _ = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    value = app.session_state["conversations"]["docs_qa"]["latest"]["value"]
    value = value.model_copy(update={"decision": decision, "answer": "UNFINISHED_ANSWER"})
    monkeypatch.setattr(client, "request_assist", lambda *a: (value, None))
    app.text_area[0].input("next question").run()
    button(app, "Gửi câu hỏi").click().run()
    state = app.session_state["conversations"]["docs_qa"]
    assert all(turn["role"] == "user" for turn in state["history"])
    assert not any("UNFINISHED_ANSWER" in item.value for item in app.markdown)
    # A later request moves the fallback into the visible session history.
    app.text_area[0].input("another question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert not any("UNFINISHED_ANSWER" in item.value for item in app.markdown)
    assert not app.exception


def test_answer_sources_distinguish_citations_from_retrieval_and_reset(ui, monkeypatch):
    import supportlens.ui_client as client
    app, _ = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    value = app.session_state["conversations"]["docs_qa"]["latest"]["value"]
    cited = value.evidence[1]
    answer = value.model_copy(update={"decision": "answer", "answer": "Final answer.",
                                     "citations": [cited.evidence_id]})
    monkeypatch.setattr(client, "request_assist", lambda *a: (answer, None))
    app.text_area[0].input("question with answer").run()
    button(app, "Gửi câu hỏi").click().run()
    labels = [item.label for item in app.expander]
    assert sum("Được trích dẫn" in label for label in labels) == 1
    assert any(cited.title in label and "Được trích dẫn" in label for label in labels)
    assert sum("Chỉ truy xuất" in label for label in labels) == len(value.evidence) - 1
    summary = next(item.value for item in app.caption if item.value.startswith("Nguồn trích dẫn:"))
    assert cited.title in summary and cited.evidence_id in summary
    assert value.evidence[0].evidence_id not in summary
    for item in value.evidence:
        assert any(item.text in element.value for element in app.markdown)
        assert any(item.evidence_id in element.value and item.doc_id in element.value
                   for element in app.caption)
    assert any("không phải xác suất" in element.value for element in app.caption)
    button(app, "＋ Hội thoại mới").click().run()
    assert not any("Được trích dẫn" in item.label or "Chỉ truy xuất" in item.label for item in app.expander)
    assert not any(item.value == "Nguồn tài liệu" for item in app.subheader)
    assert not app.exception


@pytest.mark.parametrize("reason,message", [
    ("retrieval_below_dev_threshold;gate_not_fitted",
     "Các đoạn tài liệu tìm được chưa đủ bằng chứng để hệ thống trả lời tự động."),
    ("new_backend_reason;extra_context", "new_backend_reason;extra_context"),
    ("", "Dịch vụ chưa cung cấp lý do cụ thể."),
])
def test_docs_handoff_reason_is_visible_with_sources_and_in_history(ui, monkeypatch, reason, message):
    import supportlens.ui_client as client
    app, _ = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    value = app.session_state["conversations"]["docs_qa"]["latest"]["value"]
    handoff = value.model_copy(update={"decision": "handoff", "reason": reason})
    monkeypatch.setattr(client, "request_assist", lambda *a: (handoff, None))
    app.text_area[0].input("handoff question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert any("Lý do chuyển người: " + message == item.value for item in app.markdown)
    assert any("Chỉ truy xuất" in item.label for item in app.expander)
    assert not any("Được trích dẫn" in item.label for item in app.expander)
    button(app, "Gửi câu hỏi").click().run()
    assert any("Lý do chuyển người: " + message == item.value for item in app.caption)
    assert not app.exception


def test_handoff_without_evidence_does_not_keep_previous_source_cards(ui, monkeypatch):
    import supportlens.ui_client as client
    app, _ = ui
    app.text_area[0].input("uniqueaddress").run()
    button(app, "Gửi câu hỏi").click().run()
    value = app.session_state["conversations"]["docs_qa"]["latest"]["value"]
    handoff = value.model_copy(update={"decision": "handoff", "evidence": [],
                                      "reason": "retrieval_below_dev_threshold"})
    monkeypatch.setattr(client, "request_assist", lambda *a: (handoff, None))
    app.text_area[0].input("no evidence question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert any("Không có đoạn tài liệu nguồn" in item.value for item in app.info)
    assert not any("Chỉ truy xuất" in item.label or "Được trích dẫn" in item.label for item in app.expander)
    button(app, "＋ Hội thoại mới").click().run()
    assert not any("Lý do chuyển người:" in item.value for item in app.markdown)
    assert not app.exception


def test_banking_handoff_shows_backend_reason_without_document_sources(ui, monkeypatch):
    from supportlens.contracts import AssistResponse, Latency
    import supportlens.ui_client as client
    app, _ = ui
    value = AssistResponse(request_id="synthetic-handoff", mode="banking_triage",
                           model_scope="handoff50", artifact_version="synthetic-test-head",
                           decision="handoff", reason="banking_reason_from_pipeline",
                           predicted_intent="card", score=0.3, score_method="H1",
                           latency=Latency(total_ms=1))
    monkeypatch.setattr(client, "request_assist", lambda *a: (value, None))
    app.radio(key="mode").set_value("banking_triage").run()
    app.text_area[0].input("card question").run()
    button(app, "Gửi câu hỏi").click().run()
    assert any("Lý do chuyển người: banking_reason_from_pipeline" == item.value for item in app.markdown)
    assert any(item.value == "Nhóm đề xuất · Chưa chấp nhận" for item in app.subheader)
    assert not any(item.value == "Nguồn tài liệu" for item in app.subheader)
    assert not app.exception


def test_banking_selector_only_offers_loaded_methods(ui, monkeypatch):
    import supportlens.ui_client as client
    app, _ = ui
    monkeypatch.setattr(client, "fetch_health", lambda url: ({
        "docs_methods": ["R1"], "banking_model_ready": True,
        "banking_methods": ["H1"],
        "banking_serving": {"state": "ready", "is_mock": False}}, None))
    button(app, "Kiểm tra lại kết nối").click().run()
    app.radio(key="mode").set_value("banking_triage").run()
    selector = app.selectbox(key="score_method")
    assert selector.options == ["H1"] and not selector.disabled
    assert not app.exception


@pytest.mark.parametrize("methods", [None, "H1", ["H5"], [{}]])
def test_health_rejects_invalid_method_capabilities(monkeypatch, methods):
    payload = {"docs_methods": [], "banking_model_ready": True, "banking_methods": methods}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(
        200, json=payload, request=httpx.Request("GET", "http://test/health")))
    assert fetch_health("http://test")[0] is None
