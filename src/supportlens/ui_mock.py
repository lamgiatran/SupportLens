"""Local UI demo only, without a model or network stream.

Event names are a development proposal, not the real generator contract.
"""

from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class MockStream:
    text: str
    scenario: Literal["complete", "error"] = "complete"
    cursor: int = 0
    status: Literal["running", "complete", "error", "cancelled"] = "running"
    event: Literal["delta", "done", "error", "cancelled"] = "delta"

    @property
    def visible(self) -> str:
        if self.status == "cancelled":
            return ""
        return self.text[:self.cursor]


def start_mock(mode: str, question: str, scenario: str) -> MockStream:
    if mode not in {"docs_qa", "banking_triage"} or scenario not in {"complete", "error"}:
        raise ValueError("unsupported mock mode or scenario")
    task = "document Q&A" if mode == "docs_qa" else "banking triage"
    text = (
        f"This is mock content for the {task} workspace. "
        "Text appears in chunks so you can try the streaming experience. "
        f"Demo question: “{question[:300]}”. "
        "This demo does not call a model, retrieve documents, or make real predictions. "
        "The Live API option connects to the real backend stream. "
        "You can select Cancel stream while it runs or choose the Error midway scenario "
        "to check how the interface handles the end of a response."
    )
    return MockStream(text=text, scenario=scenario)


def advance_mock(stream: MockStream, characters: int = 12) -> MockStream:
    if characters < 1:
        raise ValueError("characters must be positive")
    if stream.status != "running":
        return stream
    if stream.scenario == "error" and stream.cursor >= len(stream.text) // 2:
        return replace(stream, status="error", event="error")
    cursor = min(len(stream.text), stream.cursor + characters)
    done = cursor == len(stream.text)
    return replace(stream, cursor=cursor, status="complete" if done else "running",
                   event="done" if done else "delta")


def cancel_mock(stream: MockStream) -> MockStream:
    return replace(stream, status="cancelled", event="cancelled") if stream.status == "running" else stream
