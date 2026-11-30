"""Read the API NDJSON stream without blocking Streamlit's UI thread.

Only snapshots cross the worker/UI boundary. A cancelled or detached worker
cannot publish a response into a new conversation.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
from threading import Lock, Thread
from time import perf_counter

import httpx

from .contracts import AssistResponse, Evidence
from .ui_client import parse_assist_response


@dataclass(frozen=True)
class StreamSnapshot:
    status: str = "running"
    request_id: str | None = None
    evidence: tuple[Evidence, ...] = ()
    text: str = ""
    response: AssistResponse | None = None
    error: str | None = None
    first_content_ms: float | None = None


class AssistStream:
    def __init__(self, base_url: str, payload: dict, *, transport=None):
        self.base_url = base_url.rstrip("/")
        self.payload = deepcopy(payload)
        self._transport = transport
        self._state = StreamSnapshot()
        self._lock = Lock()
        self._client = self._response = None
        self._started = perf_counter()
        self._thread = Thread(target=self._run, daemon=True, name="supportlens-assist-stream")

    def start(self):
        self._thread.start()
        return self

    def snapshot(self) -> StreamSnapshot:
        with self._lock:
            return self._state

    def wait(self, timeout=5):
        """For acceptance checks; the UI polls snapshots instead of waiting."""
        self._thread.join(timeout)
        return self.snapshot()

    def cancel(self):
        with self._lock:
            if self._state.status != "running":
                return
            self._state = replace(self._state, status="cancelled", text="", response=None)
            response, client = self._response, self._client
        # Closing the HTTP connection signals cancellation to the API. Perform
        # cleanup off the UI thread so a blocked socket cannot freeze reset.
        def close():
            for resource in (response, client):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception:
                        pass
        Thread(target=close, daemon=True, name="supportlens-close-stream").start()

    def _fail(self, message):
        with self._lock:
            if self._state.status == "running":
                self._state = replace(self._state, status="error", text="", response=None, error=message)

    def _consume(self, event):
        if not isinstance(event, dict):
            raise ValueError("Stream event must be a JSON object")
        with self._lock:
            state = self._state
            if state.status != "running":
                return
            kind = event.get("event")
            if kind == "start":
                if state.request_id is not None or event.get("mode") != self.payload["mode"]:
                    raise ValueError("Invalid stream start or mode")
                request_id = event.get("request_id")
                if not isinstance(request_id, str) or not request_id:
                    raise ValueError("Stream start is missing request_id")
                evidence = tuple(Evidence.model_validate(item) for item in event["evidence"])
                self._state = replace(state, request_id=request_id, evidence=evidence)
            elif kind in {"delta", "done"}:
                if state.request_id is None:
                    raise ValueError("Stream content arrived before start")
                if kind == "delta":
                    token = event.get("text")
                    if not isinstance(token, str):
                        raise ValueError("Invalid stream text")
                    first = state.first_content_ms
                    if token and first is None:
                        first = (perf_counter() - self._started) * 1000
                    self._state = replace(state, text=state.text + token, first_content_ms=first)
                else:
                    response = AssistResponse.model_validate(event["response"])
                    if response.mode != self.payload["mode"] or response.request_id != state.request_id:
                        raise ValueError("Final response belongs to a different request")
                    # Never publish provisional text, even when it differs from
                    # a valid final answer. done.response is authoritative.
                    self._state = replace(state, status="complete", text="", response=response,
                                          evidence=tuple(response.evidence))
            elif kind == "error":
                self._state = replace(state, status="error", text="", response=None,
                                      error=f"Stream error: {event.get('code', 'stream_failed')}")
            else:
                raise ValueError("Unknown stream event")

    def _run(self):
        try:
            with httpx.Client(transport=self._transport, timeout=httpx.Timeout(40, connect=3)) as client:
                with self._lock:
                    if self._state.status != "running":
                        return
                    self._client = client
                with client.stream("POST", self.base_url + "/v1/assist/stream", json=self.payload) as response:
                    with self._lock:
                        self._response = response
                        if self._state.status != "running":
                            return
                    if response.status_code != 200:
                        response.read()
                        _, error = parse_assist_response(response)
                        self._fail(error)
                        return
                    for line in response.iter_lines():
                        if self.snapshot().status != "running":
                            break
                        if line.strip():
                            self._consume(json.loads(line))
                        if self.snapshot().status != "running":
                            break
                    if self.snapshot().status == "running":
                        self._fail("The stream ended before the final result arrived. Provisional content has been cleared.")
        except Exception as error:
            self._fail(f"Could not receive a complete stream: {type(error).__name__}: {error}")
        finally:
            with self._lock:
                self._client = self._response = None


def start_assist_stream(base_url, payload):
    return AssistStream(base_url, payload).start()
