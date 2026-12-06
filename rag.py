"""Retrieval-augmented question answering over the course guides (Section 3.4)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from chunking import Chunk, load_chunks
from embedding import TfidfEmbedder
from hnsw import HNSW
from vector_search import knn_exact

INSUFFICIENT = "Insufficient evidence: the course guides do not contain enough support to answer this question."


def split_question_parts(question: str) -> list[str]:
    """Split clear multi-part questions so each requested fact gets evidence."""
    parts = re.split(
        r"\s+and\s+(?=(?:how|what|why|where|when|whether|which|who|does|do|did|is|are|can|will)\b)",
        question.strip(), flags=re.IGNORECASE,
    )
    return [part.strip(" ,;?") for part in parts if part.strip(" ,;?")] or [question]


@dataclass
class EvidenceRule:
    """Documented evidence rule. ALL conditions must hold to answer.

    1. the question has a usable (non-zero) embedding;
    2. the best retrieved chunk has cosine >= min_score;
    3. at least one retrieved sentence shares >= min_overlap content terms with the
       question and has sentence cosine >= min_sentence_score (extractive support);
    4. at least min_coverage of the question's content terms occur in the retrieved
       chunks (a score alone cannot show that the question's premise is supported).
    """
    min_score: float = 0.12
    min_sentence_score: float = 0.12
    min_overlap: int = 1
    min_coverage: float = 0.50


@dataclass
class Hit:
    rank: int            # 1-based; this is the number used in [n] citations
    chunk: Chunk
    score: float


@dataclass
class RagResult:
    question: str
    method: str
    k: int
    hits: list[Hit]
    prompt: str
    answer: str
    abstained: bool
    reason: str
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    support: list[dict] = field(default_factory=list)   # selected sentences + their citation


class KnowledgeLens:
    def __init__(self, docs_dir: str, chunk_size: int = 100, overlap: int = 20,
                 M: int = 8, ef: int = 50, ef_construction: int = 64, seed: int = 42,
                 rule: EvidenceRule | None = None, chunks: list[Chunk] | None = None) -> None:
        self.chunk_size, self.overlap, self.ef = chunk_size, overlap, ef
        self.rule = rule or EvidenceRule()
        self.chunks = chunks if chunks is not None else load_chunks(docs_dir, chunk_size, overlap)
        if not self.chunks:
            raise ValueError("no chunks to index")
        self.embedder = TfidfEmbedder()
        self.matrix = self.embedder.fit_transform(self.chunks)
        self.hnsw = HNSW(M=M, ef_construction=ef_construction, seed=seed).build(self.matrix)

    # ---- (b) retrieval and ranking --------------------------------------
    def retrieve(self, question: str, k: int = 3, method: str = "exact") -> list[Hit]:
        q = self.embedder.embed(question)
        if not np.any(q):
            return []
        if k < 1:
            raise ValueError("k must be at least 1")
        k = min(k, len(self.chunks))
        if method not in {"exact", "hnsw"}:
            raise ValueError("method must be 'exact' or 'hnsw'")

        def search(vector: np.ndarray, count: int):
            if not np.any(vector):
                return []
            return (knn_exact(vector, self.matrix, count) if method == "exact"
                    else self.hnsw.search(vector, count, ef=max(self.ef, count)))

        # For an explicit multi-part question, reserve a result for each part.
        # This prevents a single topic from occupying the whole top-k list.
        parts = split_question_parts(question)
        chosen: set[int] = set()
        if len(parts) > 1:
            for part in parts:
                part_hits = search(self.embedder.embed(part), k)
                if part_hits:
                    chosen.add(part_hits[0][0])
        # Fill remaining positions with the best whole-question results.
        whole = search(q, k)
        for idx, _ in whole:
            if len(chosen) >= k:
                break
            chosen.add(idx)
        # Report scores against the original complete question, in ranked order.
        scored = [(i, float(self.matrix[i] @ q)) for i in chosen]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [Hit(r + 1, self.chunks[i], score) for r, (i, score) in enumerate(scored[:k])]

    # ---- (c) context and prompt construction ----------------------------
    @staticmethod
    def build_prompt(question: str, hits: list[Hit]) -> str:
        context = "\n\n".join(
            f"[{h.rank}] (id: {h.chunk.chunk_id} | source: {h.chunk.source} | "
            f"section: {h.chunk.heading or '-'})\n{h.chunk.text}" for h in hits)
        return (
            "You are answering questions about university course guides.\n"
            "Answer ONLY from the numbered context below. Do not use outside knowledge.\n"
            "Cite the passages that support each statement as [n]. If the context does "
            "not contain the answer, reply exactly: Insufficient evidence.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:")

    # ---- (d) extractive answer generation --------------------------------
    @staticmethod
    def _sentences(text: str) -> list[str]:
        """Candidate answer sentences. Hard-wrapped lines are joined; each bullet or
        paragraph is split at sentence ends. Table rows, images and run-ons are skipped."""
        items: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            is_new = (not items or not stripped or re.match(r"(?:[-*]|\d+\.)\s+", stripped)
                      or stripped.startswith(("|", "![", "```", "#")))
            if not stripped:
                items.append("")
            elif is_new or not items[-1]:
                items.append(stripped)
            else:
                items[-1] += " " + stripped
        out = []
        for item in items:
            item = re.sub(r"^(?:[-*]|\d+\.)\s+", "", item).strip()
            if not item or item.startswith(("|", "![", "```", "#")):
                continue
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`(\[*])", item):
                part = part.strip()
                if 4 <= len(part.split()) <= 60 and not part[0].islower():   # skip tail fragments
                    out.append(part if part[-1] in ".!?:" else part + " ...")  # mark cut-off ends
        return out

    def _select_support(self, question: str, hits: list[Hit], max_sentences: int | None = None):
        parts = split_question_parts(question)
        if max_sentences is None:
            max_sentences = len(parts)
        picked = []
        seen = set()
        full_query_vector = self.embedder.embed(question)
        for part in parts:
            expanded_part = part
            qterms = set(self.embedder.terms(expanded_part))
            qvec = self.embedder.embed(expanded_part)
            scored = []
            for h in hits:
                for sentence in self._sentences(h.chunk.text):
                    sv = self.embedder.embed(sentence)
                    # Prefer sentences relevant to this clause while retaining
                    # relevance to the complete user question for tie-breaking.
                    sim = float(sv @ qvec) + 0.5 * float(sv @ full_query_vector)
                    overlap = len(qterms & set(self.embedder.terms(sentence)))
                    if overlap >= self.rule.min_overlap and sim >= self.rule.min_sentence_score:
                        scored.append((sim, h.rank, sentence))
            scored.sort(key=lambda item: (-item[0], item[1]))
            if scored:
                sim, rank, sentence = scored[0]
                if sentence not in seen and len(picked) < max_sentences:
                    picked.append((rank, sentence, sim))
                    seen.add(sentence)
        picked.sort(key=lambda item: item[0])
        return picked

    def _check_evidence(self, question: str, hits: list[Hit], picked):
        r, checks = self.rule, []
        q = self.embedder.embed(question)
        checks.append(("usable query embedding", bool(np.any(q)),
                       "non-zero vector" if np.any(q) else "no question word is in the vocabulary"))
        top = hits[0].score if hits else 0.0
        checks.append((f"top score >= {r.min_score}", top >= r.min_score and bool(hits),
                       f"top cosine = {top:.3f}"))
        parts = split_question_parts(question)
        part_support = []
        for part in parts:
            expanded = part
            terms = set(self.embedder.terms(expanded))
            vector = self.embedder.embed(expanded)
            supported = any(
                len(terms & set(self.embedder.terms(sentence))) >= r.min_overlap
                and float(self.embedder.embed(sentence) @ vector) >= r.min_sentence_score
                for _, sentence, _ in picked
            )
            part_support.append(supported)
        checks.append((f"support for every question part (>= {r.min_overlap} shared terms, cosine >= {r.min_sentence_score})",
                       all(part_support), f"{sum(part_support)} of {len(parts)} question part(s) supported"))
        qterms = set(self.embedder.terms(question))
        ctx_terms = set()
        for h in hits:
            ctx_terms |= set(self.embedder.terms(h.chunk.text + " " + h.chunk.heading))
        cov = len(qterms & ctx_terms) / len(qterms) if qterms else 0.0
        missing = sorted(qterms - ctx_terms)
        checks.append((f"question-term coverage >= {r.min_coverage}", cov >= r.min_coverage,
                       f"coverage = {cov:.2f}; missing terms: {missing or 'none'}"))
        return checks

    def answer(self, question: str, k: int = 3, method: str = "exact") -> RagResult:
        hits = self.retrieve(question, k, method)
        prompt = self.build_prompt(question, hits)
        picked = self._select_support(question, hits) if hits else []
        checks = self._check_evidence(question, hits, picked)
        failed = [name for name, ok, _ in checks if not ok]
        if failed:
            return RagResult(question, method, k, hits, prompt, INSUFFICIENT, True,
                             "failed: " + "; ".join(failed), checks)
        answer = " ".join(f"{sentence} [{rank}]" for rank, sentence, _ in picked)
        support = [{"citation": rank, "chunk_id": hits[rank - 1].chunk.chunk_id,
                    "sentence": sentence, "sentence_score": round(sim, 3)}
                   for rank, sentence, sim in picked]
        result = RagResult(question, method, k, hits, prompt, answer, False, "evidence rule satisfied",
                           checks, support=support)
        result.citations = resolve_citations(answer, hits)
        return result


def resolve_citations(answer: str, hits: list[Hit]) -> list[dict]:
    """Map every [n] in the answer to a retrieved chunk. Unknown numbers get chunk_id None."""
    by_rank = {h.rank: h for h in hits}
    out, seen = [], set()
    for n in (int(x) for x in re.findall(r"\[(\d+)\]", answer)):
        if n in seen:
            continue
        seen.add(n)
        h = by_rank.get(n)
        out.append({"citation": n, "valid": h is not None,
                    "chunk_id": h.chunk.chunk_id if h else None,
                    "source": h.chunk.source if h else None})
    return out


# ---- (f) query inspection ---------------------------------------------------
def format_hits(hits: list[Hit], width: int = 160) -> str:
    if not hits:
        return "  (no results)"
    lines = []
    for h in hits:
        text = h.chunk.text if width <= 0 else (h.chunk.text[:width] + ("..." if len(h.chunk.text) > width else ""))
        lines.append(f"  [{h.rank}] score={h.score:.4f} id={h.chunk.chunk_id}\n"
                     f"      source={h.chunk.source} | section={h.chunk.heading or '-'}\n      text={text}")
    return "\n".join(lines)


def format_answer(result: RagResult) -> str:
    out = [result.answer]
    if result.citations:
        out.append("\nSources:")
        out += [f"  [{c['citation']}] {c['chunk_id']}" + ("" if c["valid"] else "  <-- INVALID") for c in result.citations]
    return "\n".join(out)


def format_diagnostics(result: RagResult) -> str:
    L = ["=" * 78, f"QUESTION : {result.question}",
         f"METHOD   : {result.method}   k={result.k}", "=" * 78,
         "1) RETRIEVAL (ranked results)", format_hits(result.hits),
         "\n2) EVIDENCE RULE"]
    L += [f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in result.checks]
    L += ["\n3) PROMPT SENT TO THE GENERATOR", result.prompt,
          "\n4) FINAL ANSWER", format_answer(result), "\n5) CITATION CHECK"]
    if result.abstained:
        L.append("  no citations (abstained)")
    else:
        for c in result.citations:
            L.append(f"  [{c['citation']}] -> {c['chunk_id']} ({'valid' if c['valid'] else 'INVALID'})")
        for s in result.support:
            L.append(f"  support [{s['citation']}] sentence_score={s['sentence_score']}: {s['sentence']}")
    top = result.hits[0].score if result.hits else 0.0
    if not result.hits:
        diag = "RETRIEVAL failure: nothing was retrieved (query has no usable embedding)."
    elif result.abstained:
        diag = ("Retrieval returned results (top cosine %.3f) but the evidence rule rejected them: "
                "if an answer exists in the guides, look at retrieval ranking/chunking; if the "
                "question is unsupported, abstention is correct." % top)
    elif any(not c["valid"] for c in result.citations):
        diag = "GENERATION failure: an answer cites a passage that was not retrieved."
    else:
        diag = ("Retrieval and generation both completed. If the answer is wrong, compare the "
                "retrieved text in step 1 with the question: wrong text => retrieval failure; "
                "right text but wrong sentence => generation failure.")
    L += ["\n6) WHERE COULD A FAILURE BE?", "  " + diag, "=" * 78]
    return "\n".join(L)
