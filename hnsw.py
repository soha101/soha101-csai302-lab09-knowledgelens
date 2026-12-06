"""Simplified Hierarchical Navigable Small World index (Section 3.3).

Vectors are stored unit-normalised, so cosine similarity is a dot product and
"distance" is 1 - similarity. Construction connects each new vector to its M
nearest existing vectors in every layer it belongs to (candidates found with a
beam search of width ef_construction) and trims over-full neighbour lists.
"""
from __future__ import annotations

import heapq
import math
import random

import numpy as np

from vector_search import normalize


class HNSW:
    def __init__(self, M: int = 8, ef_construction: int = 64, seed: int = 0) -> None:
        if M < 1:
            raise ValueError("M must be >= 1")
        self.M = M
        self.M0 = 2 * M                      # layer 0 keeps more links
        self.ef_construction = ef_construction
        self.mL = 1.0 / math.log(max(M, 2))
        self._rng = random.Random(seed)      # fixed seed -> reproducible levels
        self.vectors: np.ndarray | None = None
        self.levels: list[int] = []
        self.graph: list[dict[int, list[int]]] = []   # graph[layer][node] -> neighbours
        self.entry_point: int | None = None
        self.max_level = -1
        self.dist_computations = 0

    def __len__(self) -> int:
        return len(self.levels)

    # ---- helpers ---------------------------------------------------------
    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self.mL)

    def _dists(self, q: np.ndarray, ids: list[int]) -> np.ndarray:
        self.dist_computations += len(ids)
        return 1.0 - self.vectors[ids] @ q

    def _search_layer(self, q: np.ndarray, entry: list[int], ef: int, layer: int):
        """Beam search in one layer. Returns [(distance, id)] sorted nearest first."""
        visited = set(entry)
        d0 = self._dists(q, entry)
        candidates = [(float(d), i) for d, i in zip(d0, entry)]   # min-heap
        heapq.heapify(candidates)
        results = [(-d, i) for d, i in candidates]                # max-heap (negated)
        heapq.heapify(results)
        while candidates:
            d, node = heapq.heappop(candidates)
            if len(results) >= ef and d > -results[0][0]:
                break                                             # nothing closer left
            new = [n for n in self.graph[layer].get(node, []) if n not in visited]
            if not new:
                continue
            visited.update(new)
            for dn, n in zip(self._dists(q, new), new):
                dn = float(dn)
                if len(results) < ef or dn < -results[0][0]:
                    heapq.heappush(candidates, (dn, n))
                    heapq.heappush(results, (-dn, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-nd, i) for nd, i in results)

    # ---- construction ----------------------------------------------------
    def add(self, vector: np.ndarray) -> int:
        v = normalize(vector)
        if self.vectors is None:
            self.vectors = v[None, :]
        else:
            self.vectors = np.vstack([self.vectors, v])
        node = len(self.levels)
        level = self._random_level()
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for l in range(level + 1):
            self.graph[l][node] = []                 # every node is present at layer 0

        if self.entry_point is None:
            self.entry_point, self.max_level = node, level
            return node

        ep = [self.entry_point]
        for l in range(self.max_level, level, -1):   # greedy descent above the node's level
            ep = [self._search_layer(v, ep, 1, l)[0][1]]
        for l in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(v, ep, self.ef_construction, l)
            cap = self.M0 if l == 0 else self.M
            chosen = [i for _, i in found[:self.M]]
            self.graph[l][node] = chosen[:]
            for n in chosen:                         # bidirectional links
                self.graph[l][n].append(node)
                if len(self.graph[l][n]) > cap:      # keep only the nearest `cap`
                    nb = self.graph[l][n]
                    dn = self._dists(self.vectors[n], nb)
                    self.graph[l][n] = [nb[j] for j in np.argsort(dn, kind="stable")[:cap]]
            ep = [i for _, i in found]
        if level > self.max_level:
            self.entry_point, self.max_level = node, level
        return node

    def build(self, vectors: np.ndarray) -> "HNSW":
        for v in vectors:
            self.add(v)
        return self

    # ---- query -----------------------------------------------------------
    def search(self, query: np.ndarray, k: int, ef: int = 50, trace: dict | None = None
               ) -> list[tuple[int, float]]:
        """Return the best k distinct (id, cosine similarity), highest first."""
        if self.entry_point is None or k <= 0:
            return []
        q = normalize(query)
        if not np.any(q):
            return []
        ef = max(ef, k)
        ep = [self.entry_point]
        if trace is not None:
            trace.update(entry_point=self.entry_point, top_layer=self.max_level,
                         layers=[], ef=ef, k=k)
        for l in range(self.max_level, 0, -1):       # greedy in upper layers
            best = self._search_layer(q, ep, 1, l)[0][1]
            if trace is not None:
                trace["layers"].append({"layer": l, "from": ep[0], "to": best,
                                        "moved": best != ep[0]})
            ep = [best]
        found = self._search_layer(q, ep, ef, 0)     # multi-candidate beam at layer 0
        top = found[:k]
        if trace is not None:
            trace["layers"].append({"layer": 0, "from": ep[0], "candidates_kept": len(found)})
            trace["final_candidates"] = [i for _, i in top]
            trace["final_scores"] = [round(1.0 - d, 4) for d, _ in top]
        return [(i, float(1.0 - d)) for d, i in top]
