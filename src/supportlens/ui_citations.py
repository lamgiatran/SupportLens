"""Link verified answer aliases to the evidence positions used by the generator."""

from dataclasses import dataclass
import hashlib
from html import escape
import re

from .contracts import Evidence


@dataclass(frozen=True)
class CitationLink:
    alias: str
    anchor: str
    evidence: Evidence


GROUP = re.compile(r"\[(S+\s*\d+(?:\s*[,;]\s*(?:S+\s*)?\d+)*)\](?:\([^\n)]*\))?", re.I)
CODE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)")


def link_answer(answer, evidence, citations, request_id):
    """S2 means evidence[1], even when it is the first/only cited source.

    The backend assigns aliases before filtering citations or trimming the
    evidence budget. Never enumerate the citation ID list to recreate aliases.
    Unknown aliases and bare numeric brackets stay unlinked.
    """
    verified = set(citations)
    links = {}

    def replace_group(match):
        prefix = re.match(r"S+", match[1], re.I)[0].upper()
        parts = []
        for token in re.split(r"[,;]", match[1]):
            parsed = re.fullmatch(r"\s*(S+)?\s*(\d+)\s*", token, re.I)
            alias = (parsed[1] or prefix).upper() + str(int(parsed[2]))
            index = int(parsed[2]) - 1
            if 0 <= index < len(evidence) and evidence[index].evidence_id in verified:
                item = evidence[index]
                digest = hashlib.sha256(f"{request_id}\0{alias}\0{item.evidence_id}".encode()).hexdigest()[:20]
                link = links.setdefault(alias, CitationLink(alias, "source-" + digest, item))
                parts.append(f"[\\[{alias}\\]](#{link.anchor})")
            else:
                parts.append(f"[{alias}]")
        return ", ".join(parts)

    chunks = CODE.split(answer)
    linked = "".join(chunk if i % 2 else GROUP.sub(replace_group, chunk)
                     for i, chunk in enumerate(chunks))
    return linked, list(links.values())


def source_panels(links):
    """Native fragment targets reveal the selected passage without a rerun."""
    panels = []
    for link in links:
        item = link.evidence
        panels.append(
            f'<section id="{link.anchor}" class="sl-citation-source" tabindex="-1" '
            f'aria-label="Source {escape(link.alias)}">'
            f'<h3>[{escape(link.alias)}] · {escape(item.title)}</h3>'
            f'<div class="sl-source-passage">{escape(item.text)}</div>'
            f'<p class="sl-source-meta">Source ID: {escape(item.evidence_id)} · Document ID: {escape(item.doc_id)}</p>'
            '</section>')
    return "\n".join(panels)
