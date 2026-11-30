"""NDJSON transport and actual Streamlit UI transitions, with controlled streams."""

import json
from pathlib import Path
from threading import Event

import httpx
import pytest

from supportlens.ui_stream import AssistStream


PAYLOAD = {"mode": "docs_qa", "question": "address question", "history": [], "retriever": "R1"}
SOURCE = {"evidence_id": "source-a", "doc_id": "doc-a", "domain": "synthetic",
          "title": "Address source", "text": "Source content for the address.", "score": 2.0, "unit": "chunk"}
START = {"event": "start", "request_id": "r1", "mode": "docs_qa", "evidence": [SOURCE], "generating": True}


def final_response(decision="answer"):
    return {"request_id": "r1", "mode": "docs_qa", "model_scope": "multidoc2dial",
            "artifact_version": "R1+synthetic-generator", "decision": decision,
            "reason": "generator_insufficient_evidence" if decision == "handoff" else
                      "generator_invalid_citation_fallback_to_evidence" if decision == "retrieved" else
                      "generated_with_verified_citations",
            "answer": "FINAL verified answer [S1]." if decision == "answer" else None,
            "evidence": [SOURCE], "citations": ["source-a"] if decision == "answer" else [],
            "latency": {"total_ms": 12}}


def encode(event):
    return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")


def transport_for(events):
    return httpx.MockTransport(lambda request: httpx.Response(200, content=b"".join(encode(e) for e in events)))


@pytest.mark.parametrize("decision", ["answer", "retrieved", "handoff"])
def test_done_response_replaces_provisional_text(decision):
    response = final_response(decision)
    stream = AssistStream("http://test", PAYLOAD, transport=transport_for([
        START, {"event": "delta", "text": "UNVERIFIED text [S99]"},
        {"event": "done", "response": response}])).start()
    state = stream.wait()
    assert state.status == "complete" and state.text == ""
    assert state.response.decision == decision and state.response.answer == response["answer"]
    assert state.first_content_ms is not None


class GatedStream(httpx.SyncByteStream):
    def __init__(self, decision="answer"):
        self.decision = decision
        self.ready, self.release, self.closed = Event(), Event(), Event()

    def __iter__(self):
        yield encode(START)
        yield encode({"event": "delta", "text": "DRAFT chữ chưa kiểm chứng"})
        self.ready.set()
        assert self.release.wait(10), "test must release the controlled stream"
        yield encode({"event": "done", "response": final_response(self.decision)})

    def close(self):
        self.closed.set()


def gated_handle(gate):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=gate))
    handle = AssistStream("http://test", PAYLOAD, transport=transport).start()
    assert gate.ready.wait(5)
    return handle


def test_sources_arrive_early_and_cancel_closes_http_and_ignores_late_done():
    gate = GatedStream()
    stream = gated_handle(gate)
    try:
        state = stream.snapshot()
        assert state.status == "running" and state.evidence[0].evidence_id == "source-a"
        assert state.text.startswith("DRAFT")
        stream.cancel()
        assert stream.snapshot().status == "cancelled" and stream.snapshot().text == ""
        assert gate.closed.wait(5)
        gate.release.set()
        state = stream.wait()
        assert state.status == "cancelled" and state.response is None and not state.text
    finally:
        gate.release.set()


def test_cancel_before_connection_never_sends_a_request():
    calls = []
    stream = AssistStream("http://test", PAYLOAD, transport=httpx.MockTransport(
        lambda request: calls.append(request) or httpx.Response(200)))
    stream.cancel()
    stream.start()
    assert stream.wait().status == "cancelled" and not calls


@pytest.mark.parametrize("events", [
    [START, {"event": "delta", "text": "partial"}],  # EOF without done
    [{"event": "delta", "text": "before start"}],
    [START, START],
    [START, {"event": "unknown"}],
    [START, {"event": "delta", "text": 10}],
    [START, {"event": "done", "response": {**final_response(), "request_id": "another"}}],
    [START, {"event": "done", "response": {**final_response(), "citations": ["missing"]}}],
    [START, {"event": "delta", "text": "partial"}, {"event": "error", "code": "stream_failed"}],
])
def test_broken_protocol_clears_text_and_never_publishes_a_response(events):
    state = AssistStream("http://test", PAYLOAD, transport=transport_for(events)).start().wait()
    assert state.status == "error" and state.error and not state.text and state.response is None


@pytest.mark.parametrize("content", [b"<html>Bad gateway</html>", b'{"detail":{"code":"retriever_not_loaded"}}'])
def test_http_error_is_reported_without_becoming_a_completion(content):
    transport = httpx.MockTransport(lambda request: httpx.Response(503, content=content))
    state = AssistStream("http://test", PAYLOAD, transport=transport).start().wait()
    assert state.status == "error" and "503" in state.error and state.response is None


def test_start_and_empty_delta_do_not_count_as_content():
    state = AssistStream("http://test", PAYLOAD, transport=transport_for([
        START, {"event": "delta", "text": ""}, {"event": "done", "response": final_response("retrieved")}
    ])).start().wait()
    assert state.status == "complete" and state.first_content_ms is None


@pytest.fixture
def stream_ui(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import supportlens.ui_client as client
    import supportlens.ui_stream as streaming

    gates, handles = [], []
    decision = ["answer"]
    monkeypatch.setattr(client, "fetch_health", lambda url: ({
        "docs_methods": ["R1"], "banking_model_ready": False, "docs_generator_ready": True}, None))

    def start(url, payload):
        gate = GatedStream(decision[0])
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=gate))
        handle = AssistStream(url, payload, transport=transport).start()
        gates.append(gate)
        handles.append(handle)
        assert gate.ready.wait(5)
        return handle

    monkeypatch.setattr(streaming, "start_assist_stream", start)
    st.cache_data.clear()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"ui"/"app.py"))
    app.run(timeout=10)
    yield app, gates, handles, decision
    for handle, gate in zip(handles, gates):
        handle.cancel()
        gate.release.set()
        handle.wait()
    st.cache_data.clear()


def button(app, label):
    return next(item for item in app.button if item.label == label)


def submit(app):
    app.text_area[0].input(PAYLOAD["question"]).run()
    button(app, "Gửi câu hỏi").click().run()
    assert not app.exception
    assert any("DRAFT" in item.value for item in app.text)
    assert any("Address source" in item.label for item in app.expander)


@pytest.mark.parametrize("decision", ["answer", "retrieved", "handoff"])
def test_ui_renders_authoritative_done_and_only_records_final_answers(stream_ui, decision):
    app, gates, handles, selected = stream_ui
    selected[0] = decision
    submit(app)
    gates[-1].release.set()
    assert handles[-1].wait().status == "complete"
    app.run()
    assert not app.exception and not any("DRAFT" in item.value for item in app.text)
    state = app.session_state["conversations"]["docs_qa"]
    assert state["latest"]["value"].decision == decision
    assert len(state["records"]) == 1
    assistant = [turn["content"] for turn in state["history"] if turn["role"] == "assistant"]
    assert assistant == ([final_response()["answer"]] if decision == "answer" else [])
    assert any("FINAL verified" in item.value for item in app.markdown) == (decision == "answer")
    assert any("Được trích dẫn" in item.label for item in app.expander) == (decision == "answer")
    assert not button(app, "Gửi câu hỏi").disabled


def test_ui_cancel_removes_partial_text_and_does_not_add_history(stream_ui):
    app, gates, handles, _ = stream_ui
    submit(app)
    button(app, "Hủy stream").click().run()
    gates[-1].release.set()
    handles[-1].wait()
    app.run()
    state = app.session_state["conversations"]["docs_qa"]
    assert not state["history"] and state["latest"]["cancelled"]
    assert any("Đã hủy stream" in item.value for item in app.warning)
    assert not app.text and not any("FINAL verified" in item.value for item in app.markdown)
    assert not app.exception


@pytest.mark.parametrize("action", ["reset", "mode", "transport"])
def test_reset_or_context_switch_detaches_worker_and_rejects_late_completion(stream_ui, action):
    app, gates, handles, _ = stream_ui
    submit(app)
    if action == "reset":
        button(app, "＋ Hội thoại mới").click().run()
    elif action == "mode":
        app.radio(key="mode").set_value("banking_triage").run()
    else:
        app.radio(key="transport").set_value("Mock stream · Demo").run()
    assert app.session_state["assist_stream"] is None
    gates[-1].release.set()
    assert handles[-1].wait().status == "cancelled"
    app.run()
    assert app.session_state["conversations"]["docs_qa"] == {"history": [], "records": [], "latest": None}
    assert not any("DRAFT" in item.value or "FINAL verified" in item.value for item in app.text)
    assert not any("Address source" in item.label for item in app.expander)
    assert not app.exception
