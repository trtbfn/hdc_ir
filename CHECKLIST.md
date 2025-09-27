HDC vs BM25 vs SPLADE vs Dense — EN only
========================================

Run each step with a single command using your future runner, e.g.:
`python -m runner build-index --config <cfg>` and `python -m runner retrieve --config <cfg>`.

Prereqs
-------
- Python ≥3.10 on Windows
- Pip installs (suggested): `numpy scikit-learn matplotlib datasets pyserini faiss-cpu transformers sentencepiece umap-learn` (+ SPLADE deps if used)

Checklist
---------
- [ ] Preprocess once: split to 300-token passages, stride 100 (stored in each method’s index build).
- [ ] Build EN indices: BM25, SPLADE, Dense, HDC.
  - [ ] `python -m runner build-index --config configs/en.bm25.yaml`
  - [ ] `python -m runner build-index --config configs/en.splade.yaml`
  - [ ] `python -m runner build-index --config configs/en.dense.yaml`
  - [ ] `python -m runner build-index --config configs/en.hdc.yaml`
- [ ] Retrieval eval (top-10): Recall@10, nDCG@10, MRR@10 + p95 latency + index size.
  - [ ] EN: run `python -m runner retrieve --config configs/en.<method>.yaml` for each method.
- [ ] RAG eval (minimal, EN + RU): EM, F1, grounding %, p95 end-to-end.
  - [ ] Use one multilingual LLM and identical prompt across methods.
  - [ ] Feed each method’s top-10 passages; no reranker.

Notes
-----
- Dense baseline uses FAISS HNSW (M=32, efC=200, efS=64) in configs (future step).
- HDC uses CPSE from `cpse.py` (N=131,072, k_atom=64, sparsity≈1.56%).

