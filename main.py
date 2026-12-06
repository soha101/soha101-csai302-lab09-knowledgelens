"""KnowledgeLens command-line application.

Example:
  python main.py "What is sequential flooding?" --method hnsw --k 3 --diagnose
"""
from __future__ import annotations

import argparse
import sys

from rag import EvidenceRule, KnowledgeLens, format_answer, format_diagnostics, format_hits


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Semantic search + RAG over the CSAI302 lab guides")
    p.add_argument("question", help="natural-language question")
    p.add_argument("--docs-dir", default="data/docs", help="folder with the Markdown guides")
    p.add_argument("--method", choices=["exact", "hnsw"], default="exact", help="search method")
    p.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
    p.add_argument("--chunk-size", type=int, default=100, help="chunk size in words")
    p.add_argument("--overlap", type=int, default=20, help="chunk overlap in words")
    p.add_argument("--M", type=int, default=8, help="HNSW links per node")
    p.add_argument("--ef", type=int, default=50, help="HNSW query beam width")
    p.add_argument("--min-score", type=float, default=EvidenceRule.min_score,
                   help="evidence rule: minimum cosine of the best chunk")
    p.add_argument("--min-coverage", type=float, default=EvidenceRule.min_coverage,
                   help="evidence rule: minimum share of question terms found in the context")
    p.add_argument("--min-sentence-score", type=float, default=EvidenceRule.min_sentence_score,
                   help="evidence rule: minimum cosine of a supporting sentence")
    p.add_argument("--min-overlap", type=int, default=EvidenceRule.min_overlap,
                   help="evidence rule: minimum question terms shared with a supporting sentence")
    p.add_argument("--show-prompt", action="store_true", help="print the full prompt before the answer")
    p.add_argument("--diagnose", action="store_true",
                   help="print retrieval, evidence checks, prompt, answer and citation checks")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.k < 1:
        print("error: --k must be at least 1", file=sys.stderr)
        return 2
    try:
        rule = EvidenceRule(args.min_score, args.min_sentence_score, args.min_overlap, args.min_coverage)
        lens = KnowledgeLens(args.docs_dir, args.chunk_size, args.overlap, M=args.M, ef=args.ef, rule=rule)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = lens.answer(args.question, args.k, args.method)
    if args.diagnose:
        print(format_diagnostics(result))
        return 0
    print(f"Method: {args.method}  k={args.k}  chunks indexed: {len(lens.chunks)}\n")
    print("Retrieved chunks:")
    print(format_hits(result.hits, width=0))
    if args.show_prompt:
        print("\n--- PROMPT ---\n" + result.prompt + "\n--- END PROMPT ---")
    print("\nAnswer:")
    print(format_answer(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
