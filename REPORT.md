# KnowledgeLens — Lab 09 Practice Report

## 1. Design choices
* **Collection:** the seven official guides `labs/lab02/README.md` … `labs/lab08/README.md` of the CSAI302 repository
  (snapshot in `data/docs/`, commit in `data/SOURCE_COMMIT.txt`). Practice handouts and worksheets are not indexed.
* **Chunking (`chunking.py`):** each file is split into sections by heading (headings inside code fences are ignored). Each
  section is cut into word windows of `chunk_size` words with `overlap` words of overlap (default 100/20). A chunk has a
  unique id (`path#0007`), source path, heading path and text; empty chunks are never created. 181 chunks at 100/20, 113 at 200/40.
* **Embedding (`embedding.py`):** one scikit-learn TF-IDF model (sub-linear tf, L2 norm, English stop words plus question
  filler words, light plural stripping) fitted on the chunks (heading + text) and reused for queries. Offline. A query with no
  vocabulary word gets the zero vector ("no usable embedding").
* **Exact search (`vector_search.py`):** cosine similarity against every stored vector with NumPy; top-k by score, ties by index.
* **HNSW (`hnsw.py`):** levels from `random.Random(seed)` with `mL = 1/ln(M)`; per-layer neighbour lists; every vector exists
  at layer 0; entry point is the highest-level node. Insertion: greedy descent to the node's level, then at each of its layers
  a beam search (`ef_construction=64`), links to the M nearest, bidirectional edges, lists trimmed to M (2M at layer 0).
  Query: greedy (ef=1) in upper layers, then a beam search at layer 0 with a visited set, a candidate min-heap and a result max-heap.
* **RAG (`rag.py`):** retrieve top-k (exact or HNSW) → numbered context prompt (answer only from the evidence, cite `[n]`;
  shown with `--show-prompt`) → offline **extractive** answer: sentences of the retrieved chunks are scored by cosine to the
  question and copied with the rank `[n]` of their chunk. Citations are resolved against the retrieved hits, so an invented
  source id is impossible. A question with an explicit second clause ("…, and how/what/why …") is split with a simple regex;
  each clause reserves one retrieval slot and one supporting sentence so one topic cannot fill all of top-k. No domain-specific
  query expansion is used.
* **Evidence rule (configurable; all must hold):** (1) non-zero query embedding; (2) best chunk cosine ≥ 0.12; (3) every
  question part has a retrieved sentence sharing ≥ 1 term with it and cosine ≥ 0.12; (4) ≥ 50 % of the question's content terms
  occur in the retrieved chunks. Otherwise: "Insufficient evidence …". A threshold alone does not prove support, hence (3) and (4).
* **Diagnostics (`--diagnose`):** search method, ranked hits, every evidence check with its values, prompt, answer, citation
  resolution and a note on whether a failure lies in retrieval or generation.

## 2. Vector-search benchmark (`python benchmark.py`)
2000 random unit vectors, 32 dimensions, 10 random unit queries, seed 42, k = 10, M = 8, ef_construction = 64.

| setting | mean recall@10 | mean query time (ms) | mean distance evaluations |
|---|---|---|---|
| exact k-NN | 1.00 | 0.186 | 2000 |
| HNSW ef=10 | 0.43 | 0.204 | 175 |
| HNSW ef=50 | 0.92 | 0.630 | 505 |

(Times: mean of 20 repeats per query from the submitted benchmark run; they vary by machine and run, while recall is deterministic for the fixed seed and implementation.)
**Trade-off:** a larger `ef` keeps more candidates in the layer-0 beam, so more nodes are visited (175 → 505 distance
evaluations) and more true neighbours are found (recall 0.43 → 0.92), at the cost of time. Random 32-d vectors have weak
neighbourhood structure, so a narrow beam misses many. HNSW needs far fewer distance computations than brute force
(505 vs 2000), but at N = 2000 one vectorised NumPy matrix product is faster in wall-clock time than my pure-Python graph
traversal; the saving only turns into a time advantage for much larger N.

## 3. HNSW query trace (query 0, k = 10, ef = 10)
```
entry point: 520 at top layer 4
layer 4: greedy search from node 520 -> node 520 (stayed)
layer 3: greedy search from node 520 -> node 1492
layer 2: greedy search from node 1492 -> node 1492 (stayed)
layer 1: greedy search from node 1492 -> node 1793
layer 0: beam search (ef=10) started at node 1793, kept 10 candidates
final candidate ids : [1883, 367, 1756, 1179, 1903, 456, 404, 13, 1010, 646]
exact top-10 ids    : [1867, 1883, 367, 1756, 1543, 1179, 1903, 1552, 896, 1820]
```
5 of the 10 exact neighbours were found (1883, 367, 1756, 1179, 1903); the true nearest, 1867, was missed at ef = 10.

## 4. RAG evaluation (`python evaluate_rag.py`; exact search, k = 3, chunking 100/20)
Expected sources were written in `rag_questions.json` before running. "Supported?" is my manual judgement against the source
text. The script also checks that every citation resolves to a retrieved chunk and that every answer sentence occurs verbatim
in the chunk it cites (true for every answered case). Results below are the unmodified output of the final code.

| # | Type / question | Expected | Retrieved (score) | Answer and citations | Evidence checks | Supported? |
|---|---|---|---|---|---|---|
| Q1 | direct: *What is sequential flooding and which buffer replacement policies suffer from it?* | lab02 | lab02#0005 (0.374), lab02#0004 (0.224), lab02#0000 (0.132) | "LRU and Clock suffer from *sequential flooding* — scan pages that are read only once push the hot pages out. [1]" | all pass | **Yes.** |
| Q2 | paraphrase: *How does a transaction system find out that two sessions are each blocked waiting for the other?* | lab07 | lab07#0017 (0.245), lab07#0030 (0.121), lab05#0006 (0.115) | "A cycle means each transaction in that cycle is waiting on another transaction in the cycle. [1]" | all pass | **Partly.** True and from the right passage, but it does not say that the cycle is found in a wait-for graph by depth-first search. |
| Q3 | two passages: *What happens to the LSM tree memtable after a crash, and how does ARIES in Lab 8 avoid losing committed updates?* | lab04 + lab08 | lab04#0008 (0.262), lab04#0027 (0.202), lab08#0000 (0.161) | Lab 4 sentence "The LSM tree has no write-ahead log, so the memtable is lost on a crash …" [2]; Lab 8 sentence "The lab ends with a disaster recovery plan for a distributed database …" [3] | all pass ("2 of 2 question parts supported", coverage 0.73) | **Half.** The Lab 4 half is correct. The Lab 8 sentence is cited correctly but does not answer how ARIES protects committed updates. |
| Q4 | unrelated: *What is the boiling point of water at sea level?* | none | lab04#0018 (0.178), lab04#0025 (0.168), lab04#0010 (0.161) | "Insufficient evidence …" | coverage check failed (missing `boiling`, `sea`, `water`) | **Correct abstention.** |
| Q5 | misleading: *Why does Lab 4 say the B+ tree writes its pages to disk with a write-ahead log?* | none (Lab 4: the B+ tree is in memory only) | lab04#0027 (0.288), lab08#0008 (0.275), lab04#0020 (0.273) | "Only a log *flush* costs a disk write. [2]" (from Lab 8) | all pass (coverage 0.88) | **No.** It neither abstains nor corrects the false premise; the cited sentence is true but unrelated to Lab 4. |

### Comparison on Q1 (same TF-IDF model, exact search)
| chunking | k | retrieved (score) | answer |
|---|---|---|---|
| 100/20 (181 chunks) | 2 | lab02#0005 (0.374), lab02#0004 (0.224) | the same one correct sentence |
| 100/20 | 5 | adds lab02#0000 (0.132), #0001 (0.098), #0010 (0.086) | identical |
| 200/40 (113 chunks) | 2 | lab02#0003 (0.338), lab02#0000 (0.148) | identical |
| 200/40 | 5 | adds lab02#0006 (0.090), **lab06#0014 (0.057), lab08#0001 (0.057)** | identical |

The relevant chunk is rank 1 in all four settings and the answer never changes. Raising k from 2 to 5 only adds low-scoring
chunks (≤ 0.13); with 200/40 these include unrelated chunks from Labs 6 and 8, i.e. extra noise in the prompt with no gain.
Larger chunks lowered the top score (0.374 → 0.338) because the relevant passage is diluted by surrounding text.

## 5. Failure analysis and limitations
* **Retrieval failure (Q3):** the question needs a Lab 8 passage on write-ahead logging/redo. The multi-part split gave the
  second clause its own slot and a Lab 8 chunk was retrieved, but TF-IDF ranked Lab 8's *introduction* (it contains "ARIES",
  "Lab 8", "recovery") above the passages that really explain the log, and the extractive generator then copied an
  introductory sentence. The evidence rule passed because it only checks word overlap, not whether a sentence answers the clause.
* **Evidence-rule / generation failure (Q5):** the false premise shares nearly all of its words with Lab 4 and Lab 8, so
  coverage is 0.88 and the similarity (0.288) is the highest of the five questions. Term coverage checks vocabulary, not
  meaning, and an extractive generator cannot detect that the sources contradict the premise. Detecting this needs a model that
  verifies the claim against the evidence (e.g. an NLI or LLM check).
* **Other limits:** TF-IDF matches words, not meaning (the paraphrased Q2 worked because "waiting/blocked/sessions" occur
  in the source); answers are copied sentences and are not synthesised across chunks; the question splitter only recognises
  "and" followed by a question word; thresholds were set by hand on a few development questions and are not validated; five
  questions are illustrative, not statistically meaningful; the HNSW benchmark uses random vectors with N = 2000, where NumPy
  brute force is faster than my pure-Python HNSW, and the HNSW uses simplified neighbour selection (nearest M, no heuristic pruning).
