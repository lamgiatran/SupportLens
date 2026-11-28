"""Score a frozen Docs-QA system on the dialogue-held-out half of public validation."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from supportlens.docs_eval import (
    aggregate_metrics, load_evaluation_grounding, load_evaluation_split,
    paired_dialogue_bootstrap, prompt_support, query_metrics, write_report,
)
from supportlens.docs_gate import DocsGate
from supportlens.passage_ranker import PassageRanker
from supportlens.retrieval import BM25Chunks


def read(path):
    return json.loads(path.read_bytes())


def verify_hashes(directory, expected):
    for name, digest in expected.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen input differs: {name}")


def sample_dialogues(queries, domains, count, prefix):
    """Pick by query ID alone, keeping at most one turn from each dialogue."""
    sample = []
    seen = set()
    for domain in domains:
        rows = sorted((q for q in queries if q["domain"] == domain),
                      key=lambda q: (hashlib.sha256((prefix + q["query_id"]).encode()).digest(), q["query_id"]))
        picked = 0
        for row in rows:
            if row["dialogue_id"] not in seen:
                seen.add(row["dialogue_id"])
                sample.append(row)
                picked += 1
                if picked == count:
                    break
        if picked != count:
            raise ValueError(f"Insufficient distinct dialogues for {domain}")
    return sample


def gate_for(retriever):
    gate = DocsGate(**read(ROOT / f"artifacts/docs_gates/{retriever.method}.json")["gate"])
    if (gate.artifact_version, gate.score_name, gate.fitted_split, gate.target_k) != (
        retriever.version, retriever.score_name, "dev", 3
    ):
        raise ValueError("Gate is incompatible with the frozen retrieval system")
    return gate


def retrieval(args, cfg, queries, qrels, base, ranker):
    from supportlens.dense import DenseChunks, DenseEncoder, DenseEncoderConfig, HybridChunks, load_corpus_cache

    encoder = DenseEncoder(DenseEncoderConfig.load(ROOT / "configs/docs_encoder.json"), device="cpu",
                           local_files_only=True)
    matrix, cache = load_corpus_cache(base, encoder, args.data / "processed/docs_dense")
    if cache["cache_id"] != cfg["dense_cache_id"]:
        raise ValueError("Frozen dense corpus differs")
    encoder.warmup(base.tokenizer)
    hybrid = HybridChunks(base, DenseChunks(base, encoder, matrix))
    vectors = encoder.encode([q["query_text"] for q in queries])
    models = {"R1": base, "R3": hybrid, "R7": ranker}
    gates = {m: gate_for(model) for m, model in models.items()}
    metrics = {m: {"strict": [], "lenient": []} for m in models}
    accepted = {m: [] for m in models}
    with (args.out / "retrieval.private.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for i, q in enumerate(queries):
            query = q["query_text"]
            fused = hybrid.search_encoded(query, vectors[i], k=10)
            rows = {"R1": base.retrieve(query, k=10),
                    "R3": (fused, hybrid.confidence_encoded(fused, vectors[i]) if fused else None),
                    "R7": ranker.retrieve(query, k=10)}
            line = {"query_id": q["query_id"], "domain": q["domain"], "dialogue_id": q["dialogue_id"]}
            for m, (items, score) in rows.items():
                ids = [item.evidence_id for item in items]
                for relevance in metrics[m]:
                    metrics[m][relevance].append(query_metrics(ids, qrels[q["query_id"]][relevance]))
                passed = bool(items and gates[m].accepts(score))
                accepted[m].append(passed)
                line[m] = {"ids": ids, "score": score, "passes_gate": passed}
            handle.write(json.dumps(line, separators=(",", ":")) + "\n")
    methods = {}
    for m, levels in metrics.items():
        strict = levels["strict"]
        accepted_labeled = [v for keep, v in zip(accepted[m], strict) if keep and v is not None]
        errors = sum(v["hit_at_3"] == 0 for v in accepted_labeled)
        methods[m] = {level: aggregate_metrics(values) for level, values in levels.items()}
        methods[m]["gate"] = {"threshold": gates[m].threshold, "accepted": sum(accepted[m]),
                              "coverage": sum(accepted[m]) / len(queries), "labeled_accepted": len(accepted_labeled),
                              "errors_missing_strict_top3": errors,
                              "risk": errors / len(accepted_labeled) if accepted_labeled else None}
    valid = [i for i, v in enumerate(metrics["R7"]["strict"]) if v is not None]
    paired = paired_dialogue_bootstrap([queries[i]["dialogue_id"] for i in valid],
             [metrics["R7"]["strict"][i]["hit_at_3"] for i in valid],
             [metrics["R3"]["strict"][i]["hit_at_3"] for i in valid], repeats=2000, seed=42)
    domains = {}
    for domain in cfg["domains"]:
        group = [i for i in valid if queries[i]["domain"] == domain]
        domains[domain] = {"n": len(group), **{m: sum(metrics[m]["strict"][i]["hit_at_3"] for i in group)
                                               / len(group) for m in models}}
    return {"methods": methods, "paired_R7_minus_R3_strict_hit_at_3": paired,
            "strict_hit_at_3_by_domain": domains, "corpus_cache_id": cache["cache_id"]}


def check_dev(report):
    previous = read(ROOT / "runs/docs_qa/passage_ranker_metrics.json")["methods"]
    for method, recorded in report["methods"].items():
        for k in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr_at_10"):
            if not np.isclose(recorded["strict"][k], previous[method][k], rtol=0, atol=1e-10):
                raise ValueError(f"Dev reproduction differs: {method}/{k}")


def answers(args, cfg, queries, manifest, raw, base, ranker):
    from fastapi.testclient import TestClient
    from supportlens.api import create_app
    from supportlens.docs_generator import GeneratorConfig, OllamaGenerator
    from supportlens.text import JsonTokenizer

    selected = sample_dialogues(queries, cfg["domains"], cfg["per_domain"], cfg["sample_prefix"])
    write_report(args.out / "selection.private.json", [q["query_id"] for q in selected])
    docs, examples = load_evaluation_grounding(raw, manifest, selected)
    chunks = {c.chunk_id: c for c in base.chunks}
    gen_cfg = replace(GeneratorConfig.load(ROOT / "configs/default.json"), prompt_policy=cfg["prompt_policy"],
                      cache_size=0)
    gen = OllamaGenerator(gen_cfg, JsonTokenizer(args.data / "tokenizers/qwen/tokenizer.json"),
                          journal_dir=args.out / "journal")
    app = create_app(retrievers={"R7": ranker}, docs_gates={"R7": gate_for(ranker)}, generator=gen)
    records = []
    try:
        with TestClient(app) as client, (args.out / "answers.private.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as rows:
            if not client.get("/health").json()["docs_generator_ready"]:
                raise RuntimeError(gen.snapshot())
            if (gen.model_digest, gen.version) != (cfg["model_digest"], cfg["generator_version"]):
                raise ValueError(f"Frozen generator differs: {gen.snapshot()}")
            for q in selected:
                history = q["history"][-40:]
                if base.prepare_query(q["question"], history).text != q["query_text"]:
                    raise ValueError("Offline and API query packing differ")
                r = client.post("/v1/assist", json={"mode": "docs_qa", "retriever": "R7",
                                                    "question": q["question"], "history": history})
                r.raise_for_status()
                parsed = r.json()
                if parsed["cache_status"] in {"hit", "replay"}:
                    raise ValueError("Final live sample unexpectedly used a cached generation")
                attempted = parsed["cache_status"] == "miss" or parsed["latency"]["generate_ms"] is not None
                prompt = gen.build_prompt(q["question"], parsed["evidence"], history=history) if attempted else None
                visible, cited = prompt_support(prompt, parsed["citations"], chunks, examples[q["query_id"]], docs)
                record = {"query_id": q["query_id"], "domain": q["domain"], "dialogue_id": q["dialogue_id"],
                          "decision": parsed["decision"], "reason": parsed["reason"], "attempted": attempted,
                          "visible_gold": visible, "cites_visible_gold": cited, "cache_status": parsed["cache_status"],
                          "total_ms": parsed["latency"]["total_ms"], "first_display_ms": parsed["latency"]["ttft_ms"]}
                rows.write(json.dumps({**record, "answer": parsed["answer"], "citations": parsed["citations"],
                                       "evidence_ids": [e["evidence_id"] for e in parsed["evidence"]]},
                                      ensure_ascii=False) + "\n")
                rows.flush()
                records.append(record)
    finally:
        gen.client.close()
    answered = [r for r in records if r["decision"] == "answer"]
    ttft = [r["first_display_ms"] for r in answered if r["first_display_ms"] is not None]
    return {"selected": len(records), "sample_per_domain": dict(Counter(r["domain"] for r in records)),
            "unique_dialogues": len({r["dialogue_id"] for r in records}), "generator": gen.snapshot(),
            "decisions": dict(Counter(r["decision"] for r in records)),
            "reasons": dict(Counter(r["reason"] for r in records)),
            "cache": dict(Counter(r["cache_status"] for r in records)), "generation_attempts": sum(r["attempted"] for r in records),
            "attempts_with_visible_gold": sum(r["visible_gold"] for r in records),
            "answers_with_visible_gold": sum(r["visible_gold"] for r in answered),
            "answers_citing_visible_gold": sum(r["cites_visible_gold"] for r in answered),
            "api_total_p95_ms_all": float(np.percentile([r["total_ms"] for r in records], 95)),
            "first_display_n_answered": len(ttft), "first_display_p95_ms_answered": float(np.percentile(ttft, 95)) if ttft else None,
            "measurement": "Local FastAPI POST with real Ollama, warm model, distinct queries, fresh journal. First display is adapter timing, not browser paint."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this run")
    parser.add_argument("--split", choices=["dev", "heldout"], required=True)
    parser.add_argument("--stage", choices=["retrieval", "answers"], required=True)
    args = parser.parse_args()
    cfg = read(ROOT / "configs/docs_final.json")
    verify_hashes(ROOT, cfg["repo_sha256"])
    verify_hashes(args.data, cfg["data_sha256"])
    bundle = args.data / "processed/docs_qa"
    base = BM25Chunks.from_bundle(bundle, args.data / "tokenizers/minilm/tokenizer.json")
    ranker = PassageRanker.load(base, ROOT / "artifacts/docs_ranker/model.json")
    if (ranker.version, gate_for(ranker).threshold) != (cfg["ranker_version"], cfg["threshold"]):
        raise ValueError("Frozen ranker or gate differs")
    raw = args.data / "raw/multidoc2dial"
    validation = raw / "multidoc2dial_dial_validation.json" if args.stage == "answers" else None
    manifest, all_queries, qrels = load_evaluation_split(bundle, args.split, raw_validation=validation)
    queries = [q for q in all_queries if q["valid_input"]]
    args.out.mkdir(parents=True, exist_ok=False)
    header = {"split": args.split, "freeze": cfg["freeze"], "serving_commit": cfg["serving_commit"],
              "stage": args.stage, "valid_queries": len(queries), "invalid_inputs": len(all_queries) - len(queries),
              "dialogues": len({q["dialogue_id"] for q in queries}), "ranker": ranker.version}
    if args.stage == "retrieval":
        report = retrieval(args, cfg, queries, qrels, base, ranker)
        if args.split == "dev":
            check_dev(report)
    else:
        report = answers(args, cfg, queries, manifest, raw, base, ranker)
    output = args.out / f"{args.stage}_metrics.json"
    write_report(output, {**header, **report})
    print(output, flush=True)


if __name__ == "__main__":
    main()
