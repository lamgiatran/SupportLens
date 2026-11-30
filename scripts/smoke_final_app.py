"""Run the team's 20 Docs-QA, 12 Banking and eight operational acceptance cases on a local checkout."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep
import xml.etree.ElementTree as ET

import httpx


ROOT = Path(__file__).resolve().parents[1]
FAULTS = {
    "O03": ("test_docs_generator", "test_wall_deadline_cancels_a_stalled_read_and_journals_partial_only"),
    "O04": ("test_contracts_api", "test_missing_banking_model_returns_503"),
    "O05": ("test_docs_generator", "test_stream_done_overrides_partial_text_when_answer_is_rejected"),
    "O06": ("test_fast_fixes", "test_log_covers_unhandled_server_error_and_preserves_500"),
    "O07": ("test_ui_workflow", "test_blank_input_and_workspace_change_do_not_send_or_resume_mock"),
    "O08": ("test_docs_generator", "test_journal_replay_requires_model_history_and_real_source_ids"),
}


def cold_fault_cases(repo, output, python):
    report = output / "fault-tests.xml"
    node_ids = [f"tests/{module}.py::{name}" for module, name in FAULTS.values()]
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("SUPPORTLENS_")}
    child_env["PYTHONPATH"] = str(repo / "src") + os.pathsep + child_env.get("PYTHONPATH", "")
    command = [str(python), "-m", "pytest", "-q", "--junitxml", str(report), "--basetemp",
               str(output / "test-tmp"), *node_ids]
    result = subprocess.run(command, cwd=repo, env=child_env, capture_output=True, text=True, encoding="utf-8")
    (output / "fault-tests.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if not report.exists():
        raise RuntimeError("Fault tests did not produce JUnit output, see fault-tests.log")
    tests = {case.attrib["name"]: case for case in ET.parse(report).iter("testcase")}
    cases = []
    for key, (module, name) in FAULTS.items():
        node = tests.get(name)
        passed = node is not None and not any(node.find(tag) is not None for tag in ("error", "failure", "skipped"))
        cases.append({"id": key, "group": "operations", "path": "controlled regression test", "passed": passed,
                      "test": f"tests/{module}.py::{name}"})
    return cases


@contextmanager
def local_server(repo, data, out):
    import uvicorn
    if "supportlens.api" in sys.modules:
        raise RuntimeError("Start the smoke script in a fresh Python process")
    sys.path.insert(0, str(repo / "src"))
    os.environ.update({
        "SUPPORTLENS_DOCS_BUNDLE": str(data / "processed/docs_qa"),
        "SUPPORTLENS_DOCS_TOKENIZER": str(data / "tokenizers/minilm/tokenizer.json"),
        "SUPPORTLENS_DOCS_GATES": str(repo / "artifacts/docs_gates"),
        "SUPPORTLENS_PASSAGE_RANKER": str(repo / "artifacts/docs_ranker/model.json"),
        "SUPPORTLENS_GENERATOR": "ollama", "SUPPORTLENS_GENERATOR_POLICY": "v2_checked",
        "SUPPORTLENS_GENERATOR_CONFIG": str(repo / "configs/default.json"),
        "SUPPORTLENS_GENERATOR_TOKENIZER": str(data / "tokenizers/qwen/tokenizer.json"),
        "SUPPORTLENS_GENERATION_DIR": str(out / "journal"),
        "SUPPORTLENS_BANKING_MODE": "real", "SUPPORTLENS_BANKING_FACTORY": "supportlens.banking_c:load_pipeline",
        "SUPPORTLENS_BANKING_ARTIFACTS": str(repo / "artifacts/handoff50/selected"),
        "SUPPORTLENS_LOG": str(out / "requests.private.jsonl"), "SUPPORTLENS_LOG_QUESTIONS": "0",
    })
    from supportlens.api import app
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        os.environ["SUPPORTLENS_API"] = url
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 150
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise RuntimeError("Local API failed to start")
                sleep(0.1)
            health = httpx.get(url + "/health").json()
            if not (health["banking_model_ready"] and not health["banking_serving"]["is_mock"]
                    and health["docs_generator_ready"] and "R7" in health["docs_methods"]):
                raise RuntimeError(f"Incomplete local integration: {health}")
            yield url, health
        finally:
            server.should_exit = True
            thread.join(timeout=35)


def ui_case(repo, group, case, docs_transport):
    from streamlit.testing.v1 import AppTest
    mode = "docs_qa" if group.startswith("docs_") else "banking_triage"
    ui = AppTest.from_file(str(repo / "ui/app.py"), default_timeout=45).run()
    ui.radio(key="mode").set_value(mode).run()
    if mode == "docs_qa":
        ui.selectbox(key="retriever").set_value("R7").run()
        available = any(widget.key == "stream_docs" for widget in ui.checkbox)
        if docs_transport == "stream" and not available:
            raise RuntimeError("The checkout does not offer the real Docs-QA stream")
        if available:
            ui.checkbox(key="stream_docs").set_value(docs_transport == "stream").run()
    if "prior" in case:
        # Fixture one prior turn in the browser session. The UI constructs and sends the real HTTP payload.
        ui.session_state["conversations"][mode]["history"] = [{"role": "user", "content": case["prior"]}]
    ui.text_area[0].input(case["question"]).run()
    next(b for b in ui.button if b.label in {"Send question", "Gửi câu hỏi"}).click().run()
    if mode == "docs_qa" and docs_transport == "stream":
        handle = ui.session_state["assist_stream"]
        if handle is not None:
            state = handle.wait(40)
            if state.status != "complete":
                raise RuntimeError(f"The live stream ended with {state.status}: {state.error}")
            ui.run()
    if ui.exception:
        raise RuntimeError(str(ui.exception[0].message))
    record = ui.session_state["conversations"][mode]["latest"]
    if record is None or record["value"] is None:
        raise RuntimeError(record["error"] if record else "UI did not receive the response")
    value = record["value"]
    if "prior" in case and record["payload"]["history"] != [{"role": "user", "content": case["prior"]}]:
        raise ValueError("UI did not send the intended history")
    cited_docs = sorted({item.doc_id for item in value.evidence if item.evidence_id in value.citations})
    if group == "docs_supported":
        passed = value.decision == "answer" and any(case["document"] in item.doc_id.casefold()
                    and item.domain == case["domain"] for item in value.evidence if item.evidence_id in value.citations)
    elif group == "banking_id":
        passed = value.decision == "accepted" and value.predicted_intent == case["intent"]
    else:
        passed = value.decision == "handoff" and not value.answer
    return {"passed": passed, "decision": value.decision, "reason": value.reason, "intent": value.predicted_intent,
            "cited_documents": cited_docs, "cache": value.cache_status, "request_id": value.request_id,
            "version": value.artifact_version, "score": value.score, "score_method": value.score_method}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", required=True, type=Path, help="checkout with the serving code and H1 artifact")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--test-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--docs-transport", choices=["json", "stream"], default="json")
    args = parser.parse_args()
    repo, data, output = (path.resolve() for path in (args.app_root, args.data, args.out))
    output.mkdir(exist_ok=False, parents=True)
    manifest = ROOT / "configs/app_smoke_cases.json"
    scenarios = json.loads(manifest.read_bytes())
    cases = cold_fault_cases(repo, output, args.test_python.absolute())
    with local_server(repo, data, output) as (url, health):
        for group, rows in scenarios.items():
            for case in rows:
                try:
                    observation = ui_case(repo, group, case, args.docs_transport)
                except Exception as exc:
                    observation = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
                cases.append({"id": case["id"], "group": group, "path": "Streamlit AppTest / HTTP / real local models",
                              **observation})
        for key, question in [("O01", " "), ("O02", "z" * 8001)]:
            response = httpx.post(url + "/v1/assist", json={"mode": "docs_qa", "question": question})
            cases.append({"id": key, "group": "operations", "path": "local HTTP", "http": response.status_code,
                          "passed": response.status_code == 422})
        h1_examples = []
        if args.docs_transport == "stream":
            fixture = repo / "artifacts/handoff50/selected/smoke_samples.jsonl"
            for line in fixture.read_text(encoding="utf-8").splitlines():
                example = json.loads(line)
                expected = example["expected"]
                group = "banking_id" if expected["decision"] == "accepted" else "banking_id_oos"
                result = ui_case(repo, group, {**example["input"], "intent": expected["predicted_intent"]}, "stream")
                match = all(result[k] == expected[v] for k, v in
                            (("decision", "decision"), ("reason", "reason"), ("intent", "predicted_intent"),
                             ("version", "artifact_version"), ("score_method", "score_method")))
                h1_examples.append({"sample_id": example["sample_id"], "decision": result["decision"],
                                    "matches": match and abs(result["score"] - expected["score"]) < 1e-5})
    journal = [json.loads(line) for line in (output / "requests.private.jsonl").read_text(encoding="utf-8").splitlines()]
    routes = {r["request_id"]: r["path"] for r in journal if r["method"] == "POST" and r["status_code"] == 200}
    for case in cases:
        if "request_id" in case:
            expected_path = ("/v1/assist/stream" if args.docs_transport == "stream" and
                             case["group"].startswith("docs_") else "/v1/assist")
            actual = routes.get(case.pop("request_id"))
            case["http_route"] = actual
            if actual != expected_path:
                case.update(passed=False, error=f"Expected {expected_path}, observed {actual}")
    if len(cases) != 40 or len({r["id"] for r in cases}) != 40:
        raise ValueError("Expected 40 distinct planned cases")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    cases.sort(key=lambda row: row["id"])
    summary = {"app_commit": head, "case_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
               "ui_sha256": hashlib.sha256((repo / "ui/app.py").read_bytes()).hexdigest(),
               "model_digest": health["docs_generator"]["model_digest"], "banking": health["banking_serving"],
               "docs_transport": args.docs_transport, "packaged_h1_examples_outside_the_40": h1_examples,
               "scenario_count": len(cases), "passed": sum(r["passed"] for r in cases),
               "passed_by_group": dict(Counter(r["group"] for r in cases if r["passed"])),
               "count_by_group": dict(Counter(r["group"] for r in cases)), "cases": cases}
    (output / "smoke_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8", newline="\n")
    print(f"{summary['passed']} / {len(cases)} planned smoke cases passed")


if __name__ == "__main__":
    main()
