"""Drive the actual UI against a live Docs-QA API and local Ollama.

Checks real answer/citations, cancellation after partial content, reset and
fallback. The API must have a ready generator; no mocks are installed here.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import httpx
from streamlit.testing.v1 import AppTest


def button(app, label):
    return next(item for item in app.button if item.label == label)


def submit(app, question):
    app.text_area[0].input(question).run(timeout=60)
    button(app, "Send question").click().run(timeout=60)


def finish(app, *, cancel_partial=False):
    deadline = monotonic() + 70
    observed = {"sources_before_done": False, "partial_content": False}
    while monotonic() < deadline:
        if app.exception:
            raise RuntimeError(str(app.exception))
        handle = app.session_state["assist_stream"]
        if handle is None:
            return observed
        app.run(timeout=60)
        observed["sources_before_done"] |= bool(app.session_state["assist_stream"] is not None and
            any("Retrieved only" in item.label for item in app.expander))
        partial = any(item.value.strip() for item in app.text)
        observed["partial_content"] |= partial
        if cancel_partial and partial and any(item.label == "Cancel stream" for item in app.button):
            button(app, "Cancel stream").click().run(timeout=60)
            observed["cancel_requested"] = True
            return observed
        sleep(0.03)
    raise TimeoutError("UI did not reach a terminal state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8010")
    parser.add_argument("--question", default="How do I change my address?")
    parser.add_argument("--cancel-question", default="How do I renew my driver license online?")
    parser.add_argument("--output", type=Path, default=Path("runs/docs_qa/ui_stream/verification.json"))
    args = parser.parse_args()
    report = {"status": "fail", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "driver": "Streamlit AppTest; real UI, HTTP API, retrieval and Ollama",
              "scope": "integration smoke; does not grade answer correctness or browser paint latency"}
    try:
        with httpx.Client(base_url=args.api, timeout=5) as client:
            health = client.get("/health").raise_for_status().json()
        report["health"] = health
        if not health.get("docs_generator_ready"):
            raise RuntimeError("Ollama generator must be ready")
        os.environ["SUPPORTLENS_API"] = args.api
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"ui"/"app.py"))
        app.run(timeout=60)
        submit(app, args.cancel_question)
        observations = finish(app, cancel_partial=True)
        current = app.session_state["conversations"]["docs_qa"]
        cancelled = (observations.get("cancel_requested", False) and current["latest"] is not None
                     and current["latest"].get("cancelled") is True and not app.text
                     and not current["history"])
        report["cancel"] = {"question": args.cancel_question, "passed": cancelled, **observations}
        button(app, "＋ New conversation").click().run(timeout=60)
        report["reset_passed"] = (app.session_state["conversations"]["docs_qa"] == {
            "history": [], "records": [], "latest": None} and not app.text_area[0].value
            and app.session_state["assist_stream"] is None)
        submit(app, args.question)
        observations = finish(app)
        latest = app.session_state["conversations"]["docs_qa"]["latest"]
        if latest is None or latest["value"] is None:
            raise RuntimeError(f"UI has no final answer: {latest}")
        value = latest["value"]
        answer_ok = (value.decision == "answer" and bool(value.answer) and bool(value.citations)
                     and any(value.answer in item.value for item in app.markdown)
                     and any("Cited" in item.label for item in app.expander)
                     and not app.text)
        report["answer"] = {"question": args.question, "passed": answer_ok,
                            "response": value.model_dump(), **observations}
        submit(app, "Could you predict tomorrow's winning lottery numbers?")
        finish(app)
        latest = app.session_state["conversations"]["docs_qa"]["latest"]
        fallback = latest["value"] if latest else None
        report["fallback"] = {"passed": bool(fallback is not None and fallback.decision in {"handoff", "retrieved"}
                                                and not fallback.answer and not app.text),
                              "response": fallback.model_dump() if fallback else None}
        if (cancelled and report["reset_passed"] and answer_ok and report["fallback"]["passed"]
                and not app.exception):
            report["status"] = "pass"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "checks": {key: report.get(key, {}).get("passed") for key in ("cancel", "answer", "fallback")},
                      "error": report.get("error")}, ensure_ascii=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
