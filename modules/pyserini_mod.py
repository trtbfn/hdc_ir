from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


def build_index(collection_dir: str, index_dir: str, analyzer: Optional[str], threads: int = 8) -> None:
    cmd = [
        sys.executable,
        "-m",
        "pyserini.index.lucene",
        "--collection",
        "JsonCollection",
        "--input",
        collection_dir,
        "--index",
        index_dir,
        "--generator",
        "DefaultLuceneDocumentGenerator",
        "--threads",
        str(threads),
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]
    # Analyzer flags are not consistently supported across versions; skip for compatibility
    print("[pyserini] indexing:", " ".join(cmd))
    os.makedirs(index_dir, exist_ok=True)
    start = time.time()
    rc = os.system(" ".join(cmd))
    if rc != 0:
        raise RuntimeError("pyserini indexing failed. Ensure Java and pyserini are installed.")
    print(f"[pyserini] index built in {time.time() - start:.1f}s at {index_dir}")


def search(index_dir: str, queries: List[Tuple[str, str]], top_k: int, retriever_cfg: Optional[Dict[str, Any]] = None) -> List[List[Tuple[str, float]]]:
    # Support both old SimpleSearcher and new LuceneSearcher
    try:
        try:
            from pyserini.search.lucene import LuceneSearcher as _Searcher  # type: ignore
        except Exception:
            from pyserini.search import SimpleSearcher as _Searcher  # type: ignore
    except Exception as e:
        raise RuntimeError("pyserini is required for BM25 search: pip install pyserini") from e
    searcher = _Searcher(index_dir)
    try:
        rm3_cfg = (retriever_cfg or {}).get("params", {}).get("rm3", {})
        if bool(rm3_cfg.get("use", False)):
            fb_terms = int(rm3_cfg.get("fb_terms", 20))
            fb_docs = int(rm3_cfg.get("fb_docs", 10))
            orig_w  = float(rm3_cfg.get("original_query_weight", 0.5))
            try:
                # Newer versions support kwargs; older accept positional
                try:
                    searcher.set_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=orig_w)
                except Exception:
                    searcher.set_rm3(fb_terms, fb_docs, orig_w)
                print(f"[pyserini] RM3 enabled: fb_terms={fb_terms} fb_docs={fb_docs} oqw={orig_w}")
            except Exception:
                print("[pyserini] RM3 requested but not supported; continuing without RM3")
    except Exception:
        pass
    results: List[List[Tuple[str, float]]] = []
    for qid, qtext in queries:
        hits = searcher.search(qtext, k=top_k)
        results.append([(h.docid, float(h.score)) for h in hits])
    return results


