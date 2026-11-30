"""SupportLens UI: real API responses and local stream demos stay separate."""

import os
from pathlib import Path

import streamlit as st

from supportlens.ui_client import fetch_health, request_assist
from supportlens.ui_citations import link_answer, source_panels
from supportlens.ui_mock import advance_mock, cancel_mock, start_mock
from supportlens.ui_stream import start_assist_stream


st.set_page_config(page_title="SupportLens · Support workspace", layout="wide")
st.markdown("<style>" + Path(__file__).with_name("workspace.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)

API_URL = os.environ.get("SUPPORTLENS_API", "http://127.0.0.1:8000").rstrip("/")
MODES = {"docs_qa": "Document Q&A", "banking_triage": "Banking triage"}
RETRIEVERS = {"R1": "BM25 · Keyword search", "R2": "Dense · Semantic search", "R3": "Hybrid · Combined search",
              "R7": "Conversational passage ranking"}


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
    return st.text_area("Your question", key=key, max_chars=8000, height=110,
                        on_change=save_question, args=(mode,),
                        placeholder="What would you like to find in the documents?" if mode == "docs_qa"
                        else "My card payment was declined.")


def handoff_reason(reason):
    # Only translate reasons defined by the backend. Preserve unknown reasons
    # rather than guessing why a model handed a request off.
    messages = {
        "low_confidence_handoff":
            "Confidence is too low to handle this request automatically. Human review is needed.",
        "retrieval_below_dev_threshold":
            "The retrieved passages do not provide enough evidence for an automatic answer.",
        "generator_insufficient_evidence":
            "The model does not have enough evidence to answer. Human review is needed.",
        "retrieval_only_generator_not_loaded": "Answer generation is not enabled.",
        "retrieval_only_generator_not_ready": "The answer generator is not ready.",
        "generator_timeout_fallback_to_evidence": "Answer generation timed out. Showing retrieved passages only.",
        "generator_error_fallback_to_evidence": "Answer generation failed. Showing retrieved passages only.",
        "generator_no_citation_fallback_to_evidence": "The answer has no citations. Showing retrieved passages only.",
        "generator_invalid_citation_fallback_to_evidence": "The answer contains invalid citations. Showing retrieved passages only.",
        "generator_empty_fallback_to_evidence": "The model returned an empty answer. Showing retrieved passages only.",
        "generator_cancelled_fallback_to_evidence": "Answer generation was cancelled. Showing retrieved passages only.",
        "mock_development_only_no_real_prediction":
            "This is a mock demo. No prediction from a real model is available.",
    }
    code = reason.partition(";")[0].strip()
    return messages.get(code, reason.strip() or "The service did not provide a specific reason.")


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
    st.subheader("Document sources")
    if not evidence:
        st.info("No source passages are available for this request.")
        return
    cited = set(citations)
    if cited:
        st.caption("Cited sources: " + "; ".join(
            f"{item.title} ({item.evidence_id})" for item in evidence if item.evidence_id in cited))
    else:
        st.caption("These passages were retrieved but have not been cited in a completed answer.")
    for index, item in enumerate(evidence, 1):
        usage = "Cited" if item.evidence_id in cited else "Retrieved only"
        with st.expander(f"{index:02d} · {item.title} · {usage}",
                         expanded=expand_cited and (index == 1 or item.evidence_id in cited)):
            unit = "Passage" if item.unit == "chunk" else "Document"
            st.caption(f"Domain: {item.domain} · Source type: {unit}")
            st.write(item.text)
            st.caption(f"Document ID: {item.doc_id} · Source ID: {item.evidence_id}")
            st.caption(f"Retrieval score: {item.score:.3f} · This score is not the probability that the answer is correct.")


def render_response(value):
    links = []
    if value.decision == "retrieved":
        st.info("Relevant passages found. " + handoff_reason(value.reason))
    elif value.decision == "handoff":
        st.warning("Human review required.")
        st.write("Handoff reason: " + handoff_reason(value.reason))
    elif value.decision == "accepted":
        st.success("Request classified and accepted.")
    else:
        st.caption("Answer received with source citations.")
    if value.predicted_intent:
        st.subheader("Suggested intent · Not accepted" if value.decision == "handoff" else "Request intent")
        st.write(value.predicted_intent)
    if value.mode == "banking_triage" and value.score is not None:
        st.caption(f"Confidence score ({value.score_method}): {value.score:.6f}")
    if value.decision == "answer" and value.answer:
        st.subheader("Answer")
        answer, links = link_answer(value.answer, value.evidence, value.citations, value.request_id)
        st.markdown(answer)
        if links:
            st.caption("Click a citation in the answer to open the source passage below.")
            st.markdown(source_panels(links), unsafe_allow_html=True)
    render_sources(value, inline_preview=bool(links))
    with st.expander("API response details"):
        a, b, c = st.columns(3)
        a.metric("API time", f"{value.latency.total_ms:.1f} ms")
        b.metric("Passages" if value.mode == "docs_qa" else "Decision",
                 str(len(value.evidence)) if value.mode == "docs_qa" else
                 ("Accepted" if value.decision == "accepted" else "Human review"))
        method = value.artifact_version.split("-", 1)[0]
        c.metric("Method", method if method in RETRIEVERS else value.score_method or "—")
        st.caption("Details for response inspection and integration checks.")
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
    st.markdown('<div class="sl-wordmark">SupportLens</div>', unsafe_allow_html=True)
    st.caption("Document answers & request triage")
    st.divider()
    mode = st.radio("Workspace", list(MODES), format_func=MODES.get, key="mode")
    health, health_error = capabilities(API_URL)
    st.button("＋ New conversation", on_click=new_conversation, args=(mode,), use_container_width=True)
    st.caption("Start over in the selected workspace.")
    st.divider()
    with st.expander("Service status"):
        if health is None:
            st.warning("API status unavailable")
        else:
            st.caption("API connected")
            methods = ", ".join(health["docs_methods"]) or "none"
            st.caption(f"Ready retrievers: {methods}")
            st.caption("Docs-QA generator: " + ("ready" if health.get("docs_generator_ready") else "not ready"))
            st.caption("Banking: " + ("model loaded" if health["banking_model_ready"] else "model not loaded"))
            if health.get("banking_serving", {}).get("is_mock"):
                st.warning("The Banking API is using a mock for serving tests. No real model is running.")
        if st.button("Check connection", use_container_width=True):
            capabilities.clear()
            st.rerun()
    with st.expander("API address"):
        st.code(API_URL, language=None)
        st.caption("Set SUPPORTLENS_API when starting the UI.")
        if health_error:
            st.text(health_error)

st.markdown('<div class="sl-breadcrumb">SupportLens<span>/</span>' +
            ("Docs-QA" if mode == "docs_qa" else "Banking") + '</div>', unsafe_allow_html=True)
st.title(MODES[mode])
st.write("Ask a question and check the answer against the original documents." if mode == "docs_qa"
         else "Classify requests into 50 supported banking intents or flag them for human review.")

conversation = st.session_state.conversations[mode]
question = question_input(mode) if mode == "docs_qa" else None
submit_slot = st.empty() if mode == "docs_qa" else None
configuration = st.expander("Experimental settings", expanded=False) if mode == "docs_qa" else st.container()
retriever = "R1"
score_method = "H1"
use_stream = False
with configuration:
    transport = st.radio("Response mode", ["Live API", "Mock stream · Demo"], horizontal=True,
                         key="transport")
    context = (mode, transport)
    if st.session_state.get("active_context") != context:
        stop_real_stream()
        st.session_state.mock_stream = None
        st.session_state.active_context = context
    is_mock = transport != "Live API"
    if not is_mock:
        if mode == "docs_qa":
            available = health["docs_methods"] if health else None
            methods = dict(RETRIEVERS)
            if not available or "R7" not in available:
                methods.pop("R7")

            def method_label(method):
                suffix = " · not loaded" if available is not None and method not in available else ""
                return f"{method} - {methods[method]}{suffix}"

            retriever = st.selectbox("Retrieval method", list(methods),
                                     format_func=method_label, key="retriever")
            if available is not None and retriever not in available:
                st.warning(f"{retriever} not ready. Choose a loaded retriever or prepare the encoder using RUN_DENSE.md.")
            use_history = st.checkbox("Include conversation history", value=True, key="use_history")
            use_stream = st.checkbox("Stream the response", value=True, key="stream_docs")
            st.caption("History stays in this browser session. The API receives up to the 40 most recent messages.")
        else:
            banking_methods = health.get("banking_methods", ["H1"]) if health else []
            score_method = st.selectbox("Confidence method", banking_methods or ["H1"],
                                        disabled=not banking_methods, key="score_method")
            use_history = False
            st.caption("Banking classifies the current question without conversation history.")
            if health is not None and not health["banking_model_ready"]:
                st.info("The Banking model is not loaded. Requests will return a model-unavailable response. "
                        "You can also use Mock stream to try the interface.")
    else:
        use_history = False
        st.warning("MOCK DEMO · No API or model calls. Sample content is not a real answer or prediction.")
        scenario_label = st.selectbox("Stream scenario", ["Complete", "Error midway"])
        st.caption("Content appears in chunks. Use Cancel stream to stop the demo midway.")

if mode != "docs_qa":
    question = question_input(mode)
running = st.session_state.mock_stream is not None and st.session_state.mock_stream.status == "running"
running = running or (st.session_state.assist_stream is not None
                      and st.session_state.assist_stream.snapshot().status == "running")
unavailable = (not is_mock and mode == "docs_qa" and health is not None
               and retriever not in health["docs_methods"])
submitted = (submit_slot if submit_slot is not None else st).button(
    "Run mock stream" if is_mock else "Send question", type="primary", disabled=running or unavailable)

if submitted and not question.strip():
    st.warning("Enter a question before submitting.")

if submitted and question.strip():
    if is_mock:
        st.session_state.mock_stream = start_mock(mode, question.strip(),
                                                  "complete" if scenario_label == "Complete" else "error")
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
            with st.spinner("Finding passages…" if mode == "docs_qa" else "Classifying request…"):
                value, error = request_assist(API_URL, payload)
            save_result(mode, payload, value, error)

st.divider()
if is_mock:
    current = st.session_state.mock_stream

    @st.fragment(run_every=0.2 if current is not None and current.status == "running" else None)
    def stream_panel():
        stream = st.session_state.mock_stream
        if stream is None:
            st.info("Enter a question and run the demo to preview streamed content.")
            return
        if stream.status == "running":
            stream = advance_mock(stream)
            st.session_state.mock_stream = stream
            if stream.status != "running":
                st.rerun()  # Stop timer and re-enable submit on completion/error.
        st.subheader("Mock response")
        st.caption("MOCK · Browser demo content with no real model timing or sources.")
        st.text(stream.visible + (" ▍" if stream.status == "running" else ""))
        st.progress(stream.cursor / len(stream.text))
        if stream.status == "running":
            if st.button("Cancel stream"):
                st.session_state.mock_stream = cancel_mock(stream)
                st.rerun()
        elif stream.status == "complete":
            st.success("Mock stream completed.")
        elif stream.status == "error":
            st.error("Simulated error midway. The content above is incomplete. You can run the demo again.")
        else:
            st.warning("Mock stream cancelled. Provisional content has been cleared.")
        st.caption(f"Current demo event: {stream.event}")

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
                error = "Stream cancelled. Provisional content has been cleared." if cancelled else snapshot.error
                save_result(mode, stream.payload, snapshot.response, error, cancelled=cancelled,
                            first_content_ms=snapshot.first_content_ms)
                st.session_state.assist_stream = None
            st.rerun()
        st.subheader("Receiving response")
        st.write(stream.payload["question"])
        st.caption("Content is provisional until the API returns the final result.")
        if snapshot.text:
            st.text(snapshot.text + " ▍")
        else:
            st.info("Waiting for content from the API…")
        if st.button("Cancel stream", key="cancel_assist_stream"):
            stream.cancel()
            st.rerun()
        if snapshot.request_id is not None:
            render_source_list(snapshot.evidence)

    assist_stream_panel()
else:
    latest = conversation["latest"]
    if latest is None:
        st.markdown('<div class="sl-empty"><strong>No results yet</strong>'
                    'Enter a question above to start searching.</div>', unsafe_allow_html=True)
    else:
        st.subheader("Latest result")
        st.write(latest["question"])
        if latest["error"]:
            if latest.get("cancelled"):
                st.warning(latest["error"])
            else:
                st.error("No result received. Provisional content has been cleared. Check the service and try again.")
                with st.expander("Error details"):
                    st.text(latest["error"])
        else:
            render_response(latest["value"])
        with st.expander("Submitted request"):
            st.json(latest["payload"])
            if latest.get("first_content_ms") is not None:
                st.caption(f"First content received (client): {latest['first_content_ms']:.1f} ms · Not a browser paint TTFT measurement.")
    if len(conversation["records"]) > 1:
        with st.expander(f"Session history · {len(conversation['records']) - 1} previous requests"):
            for record in reversed(conversation["records"][:-1]):
                st.markdown("**Previous question**")
                st.write(record["question"])
                if record["error"]:
                    st.caption("Request unsuccessful.")
                else:
                    value = record["value"]
                    if value.decision == "answer" and value.answer:
                        st.write(value.answer)
                    if value.decision == "handoff":
                        st.caption("Handoff reason: " + handoff_reason(value.reason))
                    if value.evidence:
                        label = "Cited sources" if value.decision == "answer" and value.citations else "Retrieved sources"
                        st.caption(label + ": " + source_summary(value))
                    st.caption(f"{value.decision} · {len(value.evidence)} passages · "
                               f"{value.latency.total_ms:.1f} ms")
                st.divider()

st.caption("SupportLens · Running locally")
