"""Executable tests: python -m unittest -v test_search   (or: python test_search.py)"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from chunking import chunk_document, chunk_words, load_chunks
from hnsw import HNSW
from rag import Hit, KnowledgeLens, resolve_citations, split_question_parts
from vector_search import cosine_similarity, knn_exact, normalize

DOC_A = """# Buffer Pool
## Clock
The clock policy keeps a reference bit for every frame and a moving hand.
When a frame is needed the hand sweeps and evicts the first frame whose bit is clear.
```
# not a heading, only a code comment
```
## Encryption
Encrypted pages are padded and authenticated with a nonce for every write.
"""
DOC_B = """# Recovery
The write-ahead log records every update before the page reaches disk.
Redo repeats history after a crash and undo removes the loser transactions.
"""


def make_lens(chunk_size=15, overlap=3, **kw):
    tmp = tempfile.mkdtemp()
    Path(tmp, "a.md").write_text(DOC_A, encoding="utf-8")
    Path(tmp, "b.md").write_text(DOC_B, encoding="utf-8")
    return KnowledgeLens(tmp, chunk_size, overlap, **kw)


class TestExactSearch(unittest.TestCase):
    def test_exact_ranking_scores_and_distinct(self):
        m = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=float)
        res = knn_exact(np.array([1.0, 0.1]), m, 3)
        self.assertEqual([i for i, _ in res], [0, 2, 1])             # best first
        self.assertEqual(len({i for i, _ in res}), 3)                 # distinct
        expected = cosine_similarity(np.array([1.0, 0.1]), m)
        for i, s in res:
            self.assertAlmostEqual(s, expected[i])
        self.assertTrue(all(res[j][1] >= res[j + 1][1] for j in range(2)))
        self.assertEqual(len(knn_exact(np.array([1.0, 0.0]), m, 10)), 4)  # k > n


class TestHNSW(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.data = normalize(rng.standard_normal((300, 16)))
        self.q = normalize(rng.standard_normal(16))
        self.index = HNSW(M=8, ef_construction=64, seed=7).build(self.data)

    def test_every_vector_at_layer_zero_and_valid_entry(self):
        self.assertEqual(set(self.index.graph[0]), set(range(300)))
        self.assertEqual(self.index.levels[self.index.entry_point], self.index.max_level)
        for layer in range(len(self.index.graph)):
            for node, nbrs in self.index.graph[layer].items():
                self.assertNotIn(node, nbrs)
                self.assertTrue(all(n in self.index.graph[layer] for n in nbrs))

    def test_results_sorted_distinct_and_match_exact_with_large_ef(self):
        res = self.index.search(self.q, 10, ef=300)
        ids = [i for i, _ in res]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(res[j][1] >= res[j + 1][1] for j in range(9)))
        self.assertEqual(ids, [i for i, _ in knn_exact(self.q, self.data, 10)])

    def test_fixed_seed_is_reproducible(self):
        other = HNSW(M=8, ef_construction=64, seed=7).build(self.data)
        self.assertEqual(other.levels, self.index.levels)
        self.assertEqual(other.search(self.q, 5, ef=20), self.index.search(self.q, 5, ef=20))


class TestChunking(unittest.TestCase):
    def test_size_overlap_ids_and_no_empty_chunks(self):
        words = " ".join(f"w{i}" for i in range(50))
        windows = chunk_words(words, 20, 5)
        self.assertTrue(all(0 < len(w.split()) <= 20 for w in windows))
        self.assertEqual(windows[1].split()[:5], windows[0].split()[-5:])   # overlap
        self.assertEqual(windows[-1].split()[-1], "w49")                     # nothing lost
        chunks = chunk_document("# T\n\n\n\n## Empty\n\n## Full\nsome words here for the chunk", "x.md", 20, 5)
        self.assertTrue(all(c.text.strip() for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_headings_preserved_and_code_comments_ignored(self):
        chunks = chunk_document(DOC_A, "a.md", 50, 5)
        headings = {c.heading for c in chunks}
        self.assertIn("Buffer Pool > Clock", headings)
        self.assertIn("Buffer Pool > Encryption", headings)
        self.assertFalse(any("not a heading" in h for h in headings))
        with self.assertRaises(ValueError):
            chunk_words("a b c", 5, 5)

    def test_unique_ids_and_sources_across_files(self):
        tmp = tempfile.mkdtemp()
        Path(tmp, "a.md").write_text(DOC_A, encoding="utf-8")
        Path(tmp, "b.md").write_text(DOC_B, encoding="utf-8")
        chunks = load_chunks(tmp, 15, 3)
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertEqual({c.source for c in chunks}, {"a.md", "b.md"})


class TestCitationsAndRAG(unittest.TestCase):
    def test_citations_resolve_to_retrieved_chunks(self):
        lens = make_lens()
        for method in ("exact", "hnsw"):
            r = lens.answer("How does the clock policy choose a frame to evict?", k=3, method=method)
            self.assertFalse(r.abstained)
            retrieved_ids = {h.chunk.chunk_id for h in r.hits}
            self.assertTrue(r.citations)
            for c in r.citations:
                self.assertTrue(c["valid"])
                self.assertIn(c["chunk_id"], retrieved_ids)
            for s in r.support:   # cited sentence really occurs in the cited chunk
                text = " ".join(r.hits[s["citation"] - 1].chunk.text.split())
                self.assertIn(s["sentence"].removesuffix(" ...").strip("-* "), text)

    def test_invented_citation_is_flagged(self):
        lens = make_lens()
        hits = lens.retrieve("clock policy", 2)
        out = resolve_citations("A claim [1] and an invented one [9].", hits)
        self.assertTrue(out[0]["valid"])
        self.assertFalse(out[1]["valid"])
        self.assertIsNone(out[1]["chunk_id"])

    def test_abstains_when_no_usable_embedding(self):
        lens = make_lens()
        r = lens.answer("zxqv blorptastic?", k=3)           # no word in the vocabulary
        self.assertTrue(r.abstained)
        self.assertEqual(r.hits, [])
        self.assertIn("Insufficient evidence", r.answer)
        self.assertEqual(lens.answer("the of and", k=3).hits, [])  # only stop words

    def test_abstains_on_unrelated_question_and_below_threshold(self):
        lens = make_lens()
        r = lens.answer("What is the boiling point of water at sea level?", k=3)
        self.assertTrue(r.abstained)
        self.assertEqual(r.citations, [])
        strict = make_lens(rule=__import__("rag").EvidenceRule(min_score=0.99))
        self.assertTrue(strict.answer("How does the clock policy choose a frame?", k=3).abstained)

    def test_evidence_rule_is_more_than_a_score_threshold(self):
        # strong lexical match on 'clock policy' but most of the question's terms are unsupported
        lens = make_lens()
        r = lens.answer("Why does the clock policy use quantum entanglement superposition teleportation?", k=3)
        self.assertTrue(r.abstained)
        self.assertGreater(r.hits[0].score, lens.rule.min_score)   # score alone would have passed

    def test_course_collection_uses_only_lab_readmes(self):
        tmp = tempfile.mkdtemp()
        Path(tmp, "labs/lab02").mkdir(parents=True)
        Path(tmp, "labs/lab02/README.md").write_text("# Guide\nThe guide content is indexed.", encoding="utf-8")
        Path(tmp, "labs/lab02/practice").mkdir()
        Path(tmp, "labs/lab02/practice/STUDENT_TASK.md").write_text("# Practice\nThis must not be indexed.", encoding="utf-8")
        chunks = load_chunks(tmp, 30, 5)
        self.assertEqual({c.source for c in chunks}, {"labs/lab02/README.md"})

    def test_multi_part_question_reserves_a_result_per_part(self):
        self.assertEqual(split_question_parts("What is X, and how does Y work?"),
                         ["What is X", "how does Y work"])
        self.assertEqual(split_question_parts("What is a clock policy?"), ["What is a clock policy"])
        lens = make_lens(chunk_size=12, overlap=2)
        hits = lens.retrieve("How does the clock policy evict a frame, and how does redo repeat history after a crash?", k=2)
        self.assertEqual({h.chunk.source for h in hits}, {"a.md", "b.md"})   # one hit from each document



if __name__ == "__main__":
    unittest.main(verbosity=2)
