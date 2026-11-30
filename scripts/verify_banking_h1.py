"""Acceptance check against Cau's samples, a live API and the actual Streamlit app.

Requires a running real H1 API and the same Banking environment variables.
No HTTP, encoder or classifier is mocked. AppTest drives the local UI.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx

from check_banking_api import check_samples
from supportlens.banking_serving import runtime_from_env


FIELDS = ("predicted_intent", "score", "decision", "reason", "artifact_version", "score_method")


def differences(expected, actual):
    result = []
    for key in FIELDS:
        wanted, got = expected[key], actual.get(key)
        if key == "score":
            matches = (isinstance(got, (int, float)) and not isinstance(got, bool)
                       and isclose(wanted, got, rel_tol=1e-6, abs_tol=1e-6))
        else:
            matches = wanted == got
        if not matches:
            result.append(key)
    return result


def button(app, label):
    return next(item for item in app.button if item.label == label)


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--samples", type=Path, default=Path("artifacts/handoff50/h1/smoke_samples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/handoff50/h1_acceptance/verification.json"))
    args = parser.parse_args()
    report = {"status": "fail", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "api_url": args.api, "score_tolerance": 1e-6,
              "scope": "3 handoff samples; not a model accuracy or latency benchmark"}
    try:
        if os.environ.get("SUPPORTLENS_BANKING_MODE") != "real":
            raise ValueError("Set SUPPORTLENS_BANKING_MODE=real")
        os.environ["SUPPORTLENS_API"] = args.api
        samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(samples) != 3 or any("expected" not in sample for sample in samples):
            raise ValueError("Use Cau's three samples including their expected outputs")
        runtime = runtime_from_env(os.environ)
        runtime.start()
        if not runtime.ready or runtime.is_mock:
            raise RuntimeError(f"Real standalone pipeline not ready: {runtime.snapshot()}")
        report["standalone_startup"] = runtime.snapshot()
        with httpx.Client(base_url=args.api, timeout=60) as client:
            report["api_health"] = client.get("/health").raise_for_status().json()
            report["api_readiness"] = client.get("/ready/banking").raise_for_status().json()
            comparison = check_samples(runtime.pipeline, client, samples, method="H1")
            report["standalone_api"] = comparison
            # A direct client must receive a meaningful 4xx for unavailable methods.
            unsupported = client.post("/v1/assist", json={"mode": "banking_triage",
                "question": samples[0]["input"]["question"], "score_method": "H2"})
            report["unsupported_method"] = {"http_status": unsupported.status_code,
                                            "body": unsupported.json()}
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"))
        app.run(timeout=60)
        app.radio(key="mode").set_value("banking_triage").run(timeout=60)
        if app.exception:
            raise RuntimeError(str(app.exception))
        report["ui_methods"] = app.selectbox(key="score_method").options
        cases = []
        for sample, compared in zip(samples, comparison["cases"]):
            app.text_area[0].input(sample["input"]["question"]).run(timeout=60)
            button(app, "Gửi câu hỏi").click().run(timeout=60)
            if app.exception:
                raise RuntimeError(str(app.exception))
            record = app.session_state["conversations"]["banking_triage"]["latest"]
            if record["error"] or record["value"] is None:
                raise RuntimeError(f"UI request failed: {record['error']}")
            actual = record["value"].model_dump()
            expected = sample["expected"]
            different = {"standalone": differences(expected, compared["standalone"]),
                         "api": differences(expected, compared["api"]),
                         "ui": differences(expected, actual)}
            handoff = actual["decision"] == "handoff"
            checks = {
                "intent_visible": any(item.value == actual["predicted_intent"] for item in app.markdown),
                "decision_visible": any(item.value == ("Chuyển hỗ trợ" if handoff else "Chấp nhận")
                                        for item in app.metric),
                "score_visible": any(f"{actual['score']:.6f}" in item.value for item in app.caption),
                "handoff_reason_visible": not handoff or any(
                    item.value.startswith("Lý do chuyển người:") for item in app.markdown),
                "no_document_sources": not actual["evidence"] and not actual["citations"],
                "no_history_sent": record["payload"]["history"] == [],
            }
            cases.append({"sample_id": sample["sample_id"], "question": sample["input"]["question"],
                          "status": "pass" if not any(different.values()) and all(checks.values()) else "fail",
                          "expected": expected, "standalone": compared["standalone"], "api": compared["api"],
                          "ui": {key: actual[key] for key in FIELDS},
                          "different_fields": different, "ui_checks": checks})
        report["cases"] = cases
        button(app, "＋ Hội thoại mới").click().run(timeout=60)
        report["ui_reset_passed"] = (
            not app.exception and app.text_area[0].value == "" and not app.metric
            and app.session_state["conversations"]["banking_triage"] == {
                "history": [], "records": [], "latest": None})
        artifact_dir = Path(os.environ["SUPPORTLENS_BANKING_ARTIFACTS"])
        report["artifact_sha256"] = {name: hashlib.sha256((artifact_dir / name).read_bytes()).hexdigest()
                                    for name in ("head.joblib", "manifest.json", "encoder_config.json", "smoke_samples.jsonl")}
        report["encoder"] = asdict(runtime.pipeline.encoder.config)
        report["runtime"] = {"python": platform.python_version(), "platform": platform.platform(),
                             "packages": {name: version(name) for name in
                                 ("numpy", "scikit-learn", "sentence-transformers", "torch", "transformers", "streamlit")}}
        unsupported_ok = (unsupported.status_code == 422
                          and unsupported.json().get("detail", {}).get("code") == "banking_method_not_supported")
        if (comparison["status"] == "pass" and all(case["status"] == "pass" for case in cases)
                and report["ui_methods"] == ["H1"] and report["ui_reset_passed"] and unsupported_ok):
            report["status"] = "pass"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "cases": [{"sample_id": case["sample_id"], "status": case["status"]}
                                for case in report.get("cases", [])], "error": report.get("error")}, ensure_ascii=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
