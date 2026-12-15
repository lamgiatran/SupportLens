from supportlens.contracts import Evidence
from supportlens.ui_citations import link_answer, source_panels


def sources():
    return [Evidence(evidence_id=f"chunk-{n}", doc_id=f"doc-{n}", domain="dmv",
                     title=f"Source {n}", text=f"Passage {n}", score=1, unit="chunk")
            for n in range(1, 4)]


def test_s2_links_to_second_evidence_when_it_is_the_only_citation():
    evidence = sources()
    evidence[1].text = "You must file your appeal within 30 days of the date of conviction."
    answer, links = link_answer("You have 30 days [S2].", evidence, ["chunk-2"], "request-a")
    assert len(links) == 1 and links[0].evidence.evidence_id == "chunk-2"
    assert f"[\\[S2\\]](#{links[0].anchor})" in answer
    assert "30 days" in source_panels(links)


def test_grouped_aliases_use_evidence_positions_instead_of_citation_order():
    answer, links = link_answer("First [S2, S1]; again [S1, 2].", sources(),
                                ["chunk-2", "chunk-1"], "request-a")
    assert [(link.alias, link.evidence.evidence_id) for link in links] == [
        ("S2", "chunk-2"), ("S1", "chunk-1")]
    assert answer.count("#" + links[0].anchor) == 2
    assert answer.count("#" + links[1].anchor) == 2


def test_unverified_unknown_and_bare_numeric_brackets_are_not_links():
    answer, links = link_answer("Dates [30], source [S1], unknown [S9].", sources(), [], "request-a")
    assert links == [] and "](#" not in answer
    assert "[30]" in answer and "[S9]" in answer


def test_extended_namespace_and_code_are_handled_without_linking_code():
    answer, links = link_answer("Text [SS1]. `code [S1]`\n```\n[S2]\n```", sources(),
                                ["chunk-1", "chunk-2"], "request-a")
    assert [link.alias for link in links] == ["SS1"]
    assert "`code [S1]`" in answer and "```\n[S2]\n```" in answer


def test_source_markup_escapes_corpus_text_and_targets_are_scoped_to_response():
    evidence = sources()
    evidence[0].title = '<img src=x onerror="alert(1)">'
    evidence[0].text = '<script>alert("source")</script>'
    _, first = link_answer("Text [S1]", evidence, ["chunk-1"], "request-a")
    _, second = link_answer("Text [S1]", evidence, ["chunk-1"], "request-b")
    assert first[0].anchor != second[0].anchor
    html = source_panels(first)
    assert '<section id="' + first[0].anchor + '"' in html
    assert "<script>" not in html and "<img " not in html
    assert "&lt;script&gt;" in html
