"""Exact search vs simplified HNSW on random unit vectors (Section 5)."""
from __future__ import annotations

import argparse
import time

import numpy as np

from hnsw import HNSW
from vector_search import knn_exact, normalize

SEED, N, DIM, N_QUERIES, K, M, EF_CONSTRUCTION, REPEAT = 42, 2000, 32, 10, 10, 8, 64, 20


def timed(fn, repeat: int) -> tuple[object, float]:
    """Run fn `repeat` times; return the last result and the mean time in ms."""
    t0 = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    return out, (time.perf_counter() - t0) / repeat * 1000.0


def run(n: int = N, dim: int = DIM, n_queries: int = N_QUERIES, k: int = K, M: int = M,
        seed: int = SEED, repeat: int = REPEAT) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    data = normalize(rng.standard_normal((n, dim)))
    queries = normalize(rng.standard_normal((n_queries, dim)))
    index = HNSW(M=M, ef_construction=EF_CONSTRUCTION, seed=seed).build(data)
    truth = [[i for i, _ in knn_exact(q, data, k)] for q in queries]

    rows = []
    _, ms = zip(*[timed(lambda q=q: knn_exact(q, data, k), repeat) for q in queries])
    rows.append({"setting": "exact k-NN", "recall@10": 1.0, "query_ms": float(np.mean(ms)), "dist_evals": float(n)})
    for ef in (10, 50):
        recalls, times, evals = [], [], []
        for q, gt in zip(queries, truth):
            before = index.dist_computations
            found, ms_q = timed(lambda q=q: index.search(q, k, ef=ef), repeat)
            evals.append((index.dist_computations - before) / repeat)
            recalls.append(len({i for i, _ in found} & set(gt)) / k)
            times.append(ms_q)
        rows.append({"setting": f"HNSW ef={ef}", "recall@10": float(np.mean(recalls)),
                     "query_ms": float(np.mean(times)), "dist_evals": float(np.mean(evals))})

    trace: dict = {}
    index.search(queries[0], k, ef=10, trace=trace)
    trace["query_index"] = 0
    trace["exact_top10"] = truth[0]
    return rows, trace


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows, trace = run()
    print(f"seed={SEED} vectors={N} dim={DIM} queries={N_QUERIES} k={K} M={M} "
          f"ef_construction={EF_CONSTRUCTION}\n")
    print("| setting | mean recall@10 | mean query time (ms) | mean distance evaluations |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['setting']} | {r['recall@10']:.2f} | {r['query_ms']:.3f} | {r['dist_evals']:.0f} |")
    print("\nHNSW query trace (query 0, k=10, ef=10)")
    print(f"  entry point: {trace['entry_point']} at top layer {trace['top_layer']}")
    for step in trace["layers"]:
        if step["layer"] > 0:
            print(f"  layer {step['layer']}: greedy search from node {step['from']} -> node {step['to']}"
                  f"{'' if step['moved'] else ' (stayed)'}")
        else:
            print(f"  layer 0: beam search (ef={trace['ef']}) started at node {step['from']}, "
                  f"kept {step['candidates_kept']} candidates")
    print(f"  final candidate ids : {trace['final_candidates']}")
    print(f"  final cosine scores : {trace['final_scores']}")
    print(f"  exact top-10 ids    : {trace['exact_top10']}")


if __name__ == "__main__":
    main()
