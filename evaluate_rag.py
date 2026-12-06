"""RAG evaluation (Section 3.5): five questions + a k / chunking comparison."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rag import KnowledgeLens, RagResult

CONFIGS = [(100, 20), (200, 40)]     # (chunk size, overlap) for the comparison


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def check(result: RagResult, expected: list[str], question_type: str = "") -> dict:
    """Automatic evidence checks. Final 'supported' judgement is made by a human (REPORT.md)."""
    retrieved = {h.chunk.source for h in result.hits}
    cited = {c["source"] for c in result.citations if c["valid"]}
    unsupported = expected == []
    out = {
        "abstained": result.abstained,
        "abstention_correct": result.abstained == unsupported,
        "expected_retrieved": sorted(set(expected) & retrieved),
        "expected_missing_from_retrieval": sorted(set(expected) - retrieved),
        "expected_cited": sorted(set(expected) & cited),
        "all_expected_sources_retrieved": set(expected).issubset(retrieved),
        "all_expected_sources_cited": set(expected).issubset(cited),
        "citations_valid": all(c["valid"] for c in result.citations),
    }
    if not result.abstained:
        by_rank = {h.rank: norm(h.chunk.text) for h in result.hits}
        ok = True
        for s in result.support:        # each sentence must literally occur in the chunk it cites
            sent = norm(s["sentence"]).removesuffix(" ...")
            ok &= sent in by_rank[s["citation"]]
        out["sentences_copied_from_cited_chunk"] = ok
    return out


def show(lens: KnowledgeLens, q: dict, k: int, method: str) -> dict:
    r = lens.answer(q["question"], k, method)
    info = check(r, q["expected_sources"], q.get("type", ""))
    return {"id": q["id"], "type": q["type"], "question": q["question"], "k": k,
            "chunking": f"{lens.chunk_size}/{lens.overlap}", "n_chunks": len(lens.chunks),
            "expected_sources": q["expected_sources"],
            "retrieved": [{"rank": h.rank, "chunk_id": h.chunk.chunk_id, "source": h.chunk.source,
                           "score": round(h.score, 4), "text": h.chunk.text} for h in r.hits],
            "answer": r.answer, "reason": r.reason,
            "citations": [c["chunk_id"] for c in r.citations],
            "support": r.support,
            "evidence_checks": [{"check": n, "passed": ok, "detail": d} for n, ok, d in r.checks],
            "automatic_checks": info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs-dir", default="data/docs")
    ap.add_argument("--questions", default="rag_questions.json")
    ap.add_argument("--method", choices=["exact", "hnsw"], default="exact")
    ap.add_argument("--k", type=int, default=3, help="k for the five-question run")
    ap.add_argument("--out", default="rag_eval_results.json")
    args = ap.parse_args()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    results = {"method": args.method, "five_questions": [], "comparison": []}

    lens = KnowledgeLens(args.docs_dir, *CONFIGS[0])
    print(f"## Five questions (method={args.method}, k={args.k}, chunking={CONFIGS[0][0]}/{CONFIGS[0][1]})")
    for q in questions:
        row = show(lens, q, args.k, args.method)
        results["five_questions"].append(row)
        print(f"\n{q['id']} [{q['type']}] {q['question']}")
        print("  expected :", q["expected_sources"] or "UNSUPPORTED (expect abstention)")
        for h in row["retrieved"]:
            print(f"  retrieved [{h['rank']}] {h['chunk_id']}  score={h['score']}")
        print("  answer   :", row["answer"])
        print("  checks   :", row["automatic_checks"])

    cmp_q = questions[0]      # one answerable question (Q1)
    print(f"\n## Comparison on {cmp_q['id']}: k in (2, 5) x chunking {CONFIGS}  (method={args.method})")
    for cs, ov in CONFIGS:
        lens_c = KnowledgeLens(args.docs_dir, cs, ov)
        for k in (2, 5):
            row = show(lens_c, cmp_q, k, args.method)
            results["comparison"].append(row)
            top = row["retrieved"][0] if row["retrieved"] else None
            print(f"\n  chunking={cs}/{ov} ({row['n_chunks']} chunks)  k={k}")
            print("   retrieved:", [(h["chunk_id"].split("labs/")[-1], h["score"]) for h in row["retrieved"]])
            print("   answer   :", row["answer"])
            print("   checks   :", row["automatic_checks"])
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
