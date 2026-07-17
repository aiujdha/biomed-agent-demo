"""Dense vs Hybrid retrieval comparison.

Usage:
    uv run python evals/run_hybrid_eval.py

Runs the same case set as run_rag_eval.py twice — once with dense-only retrieval
and once with hybrid (dense + BM25 fused via RRF) — and prints a side-by-side
comparison of top-source hit rate and term coverage. Exits non-zero if the
hybrid run regresses any case that dense passes.
"""

import json
import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from app.core.container import embedding_model, llm_client, vector_store
from app.ingestion.pipeline import build_sample_chunks
from app.services.query_service import QueryService


def _run(qs: QueryService, cases: list[dict], top_k: int = 3) -> list[dict]:
    out = []
    for case in cases:
        response = qs.answer(question=case["question"], top_k=top_k)
        top_source = response.sources[0].source if response.sources else ""
        source_ok = case["expected_source"] in top_source
        text = (response.answer + " " + " ".join(s.text for s in response.sources)).lower()
        term_results = {t: t.lower() in text for t in case["expected_terms"]}
        terms_ok = all(term_results.values())
        out.append(
            {
                "id": case["id"],
                "source_match": source_ok,
                "top_source": top_source,
                "terms_all_found": terms_ok,
                "passed": source_ok and terms_ok,
            }
        )
    return out


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    cases = json.loads((project_root / "evals" / "rag_cases.json").read_text())

    chunks = build_sample_chunks(project_root / "samples")
    vectors = embedding_model.embed_documents([c.text for c in chunks])
    vector_store.clear()
    vector_store.add(chunks, vectors)

    dense = QueryService(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_client=llm_client,
        rag_mode="dense",
    )
    hybrid = QueryService(
        vector_store=vector_store,
        embedding_model=embedding_model,
        llm_client=llm_client,
        rag_mode="hybrid",
    )

    dense_results = _run(dense, cases)
    hybrid_results = _run(hybrid, cases)

    dense_hits = sum(r["source_match"] for r in dense_results)
    hybrid_hits = sum(r["source_match"] for r in hybrid_results)
    dense_pass = sum(r["passed"] for r in dense_results)
    hybrid_pass = sum(r["passed"] for r in hybrid_results)

    print("=" * 64)
    print(f"Dense vs Hybrid — {len(cases)} cases")
    print("=" * 64)
    print(f"{'id':<16} {'dense src':<10} {'hybrid src':<11} {'dense pass':<11} {'hybrid pass'}")
    for d, h in zip(dense_results, hybrid_results, strict=True):
        print(
            f"{d['id']:<16} "
            f"{'Y' if d['source_match'] else 'N':<10} "
            f"{'Y' if h['source_match'] else 'N':<11} "
            f"{'Y' if d['passed'] else 'N':<11} "
            f"{'Y' if h['passed'] else 'N'}"
        )
    print("-" * 64)
    print(f"source hits:   dense {dense_hits}/{len(cases)}  |  hybrid {hybrid_hits}/{len(cases)}")
    print(f"fully passed:  dense {dense_pass}/{len(cases)}  |  hybrid {hybrid_pass}/{len(cases)}")
    print("=" * 64)

    comparison = [
        {
            "id": d["id"],
            "dense_source_match": d["source_match"],
            "hybrid_source_match": h["source_match"],
            "dense_passed": d["passed"],
            "hybrid_passed": h["passed"],
        }
        for d, h in zip(dense_results, hybrid_results, strict=True)
    ]
    print(json.dumps(comparison, indent=2, ensure_ascii=False))

    # Fail only if hybrid regresses a case dense passes (source match).
    regressions = [
        (d["id"]) for d, h in zip(dense_results, hybrid_results, strict=True)
        if d["source_match"] and not h["source_match"]
    ]
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
