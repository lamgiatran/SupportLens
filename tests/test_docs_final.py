import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_docs_final import sample_dialogues, verify_hashes
from supportlens.docs_eval import load_dev, load_evaluation_split


def test_serving_sample_is_order_invariant_and_uses_distinct_dialogues():
    queries = [{"query_id": f"{domain}-{i}:{turn}", "domain": domain, "dialogue_id": f"{domain}-{i}"}
               for domain in ("a", "b") for i in range(4) for turn in (1, 3, 5)]
    params = ["a", "b"], 3, "prefix/"
    sample = sample_dialogues(queries, *params)
    assert sample == sample_dialogues(queries[::-1], *params)
    assert len({q["dialogue_id"] for q in sample}) == 6
    assert [q["domain"] for q in sample] == ["a"] * 3 + ["b"] * 3
    with pytest.raises(ValueError, match="Insufficient"):
        sample_dialogues(queries, ["a"], 5, "prefix/")


def test_freeze_rejects_a_changed_model(tmp_path):
    p = tmp_path / "model"
    p.write_bytes(b"version-1")
    expected = {"model": hashlib.sha256(p.read_bytes()).hexdigest()}
    verify_hashes(tmp_path, expected)
    p.write_bytes(b"version-2")
    with pytest.raises(ValueError, match="Frozen input"):
        verify_hashes(tmp_path, expected)


def test_loading_dev_does_not_read_heldout_and_checks_split_ids(tmp_path):
    def manifest(dialogues, queries):
        files = {"splits.json": json.dumps({"dialogues": dialogues}),
                 "queries.dev.jsonl": "\n".join(json.dumps(q) for q in queries),
                 "qrels.dev.jsonl": json.dumps({"query_id": "d:1"})}
        for name, content in files.items():
            (tmp_path / name).write_bytes(content.encode())
        digests = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
        (tmp_path / "manifest.json").write_text(json.dumps({"files_sha256": digests}), encoding="utf-8")

    groups = {"train": ["t"], "dev": ["d"], "heldout": ["h"]}
    row = {"query_id": "d:1", "dialogue_id": "d"}
    manifest(groups, [row])
    assert load_dev(tmp_path)[1] == [row]
    manifest(groups, [row, row])
    with pytest.raises(ValueError, match="unique"):
        load_dev(tmp_path)
    manifest({**groups, "heldout": ["d"]}, [row])
    with pytest.raises(ValueError, match="overlapping"):
        load_evaluation_split(tmp_path, "heldout")
