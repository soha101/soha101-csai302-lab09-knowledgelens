# KnowledgeLens — semantic search and RAG over the CSAI302 lab guides

A command-line semantic search application and extractive RAG pipeline. The project implements configurable Markdown chunking, TF-IDF embeddings, exact cosine k-NN, a simplified HNSW index, evidence checks, prompt inspection and citations. It uses NumPy and scikit-learn; it does **not** use FAISS, hnswlib, a vector database or an end-to-end RAG framework.

## Document collection

The bundled corpus contains the seven official guide files `labs/lab02/README.md` through `labs/lab08/README.md` from the CSAI302 course repository. Practice handouts, worksheets and other non-guide Markdown files are excluded from indexing and from the ZIP. The source revision is recorded in `data/SOURCE_COMMIT.txt`. The original relative paths are preserved under `data/docs/`.

To refresh the documents manually:

```bash
git clone https://github.com/7ossam-amir/csai302-course
# Copy only labs/lab02/README.md ... labs/lab08/README.md into data/docs/labs/,
# preserving the labs/labNN/README.md directory structure.
```

The included documents are sufficient to run the application; no download is needed.

## Install

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run the application

Run commands from the `knowledgelens` project directory:

```bash
python main.py "What is sequential flooding?"
python main.py "What is sequential flooding?" --method hnsw --k 5 --ef 50 --M 8
python main.py "What is sequential flooding?" --show-prompt
python main.py "What is sequential flooding?" --diagnose
python main.py "..." --chunk-size 200 --overlap 40 --min-score 0.15 --min-coverage 0.6
```

Options include:

- `--method {exact,hnsw}` and `--k`: retrieval method and number of passages.
- `--chunk-size` and `--overlap`: configurable word-window chunking.
- `--M` and `--ef`: HNSW construction/query settings.
- `--min-score`, `--min-sentence-score`, `--min-overlap` and `--min-coverage`: documented evidence rule.
- `--show-prompt`: print the complete prompt before answer generation.
- `--diagnose`: show the search method, ranked results, evidence checks, prompt, answer and citation resolution.

For clear multi-part questions, the retriever reserves evidence for each part. The answerer requires support for every part. The RAG evaluation includes a misleading-premise case. The current lexical evidence rule can accept a misleading premise when its terms overlap with unrelated passages; this is recorded as a false-positive limitation in REPORT.md.

## Experiments and tests

```bash
python benchmark.py
python evaluate_rag.py
python -m unittest -v test_search
```

- `benchmark.py` compares exact k-NN, HNSW `ef=10`, and HNSW `ef=50` on 2,000 normalized 32-dimensional vectors, 10 queries, `k=10`, fixed seed 42 and fixed `M=8`. It reports mean recall@10, query time, distance evaluations and an HNSW traversal trace.
- `evaluate_rag.py` runs the five questions in `rag_questions.json`, records retrieved passages, scores, answers, citations and automatic evidence checks, and compares `k=2` vs `k=5` under chunk sizes `100/20` and `200/40`. Results are saved to `rag_eval_results.json`.
- `test_search.py` contains 14 executable tests for exact ranking, HNSW structure and results, reproducibility, chunking, metadata, citations, RAG abstention, the evidence rule and multi-part retrieval.

## Files

- `main.py` — command-line application.
- `chunking.py`, `embedding.py` — document chunking and TF-IDF vectors.
- `vector_search.py`, `hnsw.py` — exact cosine k-NN and simplified HNSW.
- `rag.py` — retrieval, prompt construction, extractive answers, evidence rules and citations.
- `benchmark.py` — reproducible vector-search experiment and HNSW trace.
- `evaluate_rag.py`, `rag_questions.json` — five-question RAG evaluation and comparison.
- `test_search.py` — executable tests.
- `REPORT.md` — design, experiment results, evaluation and limitations.
- `data/docs/` — seven course guide Markdown files used by the application.
- `data/SOURCE_COMMIT.txt` — source revision for the bundled documents.
