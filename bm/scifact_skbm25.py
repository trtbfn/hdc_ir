"""
scifact_skbm25_compat.py
---------------------------------
Index & evaluate SciFact with SketchBM25 (single-file library), robust to constructor/search API changes.

Requirements:
- numpy
- skbm25_single_file.py (in the same folder or on PYTHONPATH)
- Optional: ir_datasets (fallback dataset source)

Usage:
  python scifact_skbm25_compat.py \
    --out_dir ./runs/scifact_skbm25 \
    --model bm25 --sidf cms --dim 1024 --top_k 10 --workers 8 \
    --passage_len 300 --stride 100 --epsilon 0.01 --delta 0.01 \
    --cosine   # or --l2
    --no_faiss # (optional) force NumPy search fallback
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Dict, Iterable, List, Optional, Tuple, Any
from zipfile import ZipFile

import numpy as np

# ---------- Import library ----------
try:
    from skbm25_single_file import SketchBM25 as _SketchBM25
    import skbm25_single_file as _lib_mod
except Exception as e:
    raise RuntimeError(
        "Could not import SketchBM25 from skbm25_single_file.py. "
        "Place 'skbm25_single_file.py' next to this script or add it to PYTHONPATH."
    ) from e


# ---------- Constructor compatibility wrapper ----------
def SketchBM25_compat(**kwargs):
    """
    Introspects _SketchBM25.__init__ and maps our kwargs to what the library supports.
    Silently drops unknown kwargs; maps common aliases.
    """
    sig = inspect.signature(_SketchBM25.__init__)
    params = set(sig.parameters.keys())

    # Map dimension
    if "dim" in kwargs and "dim" not in params:
        for alt in ["D", "sketch_dim", "hash_dim", "d", "size", "m", "dimensionality"]:
            if alt in params:
                kwargs[alt] = kwargs.pop("dim")
                break
        else:
            # library derives it internally -> drop
            kwargs.pop("dim")

    # Map SIDF mode
    if "sidf_mode" in kwargs and "sidf_mode" not in params and "sidf" in params:
        kwargs["sidf"] = kwargs.pop("sidf_mode")

    # Map metric name
    if "metric" in kwargs and "metric" not in params:
        for alt in ["distance", "sim", "metric_name"]:
            if alt in params:
                kwargs[alt] = kwargs.pop("metric")
                break
        else:
            kwargs.pop("metric")

    # Workers
    if "workers" in kwargs and "workers" not in params:
        for alt in ["num_workers", "threads", "n_threads"]:
            if alt in params:
                kwargs[alt] = kwargs.pop("workers")
                break
        else:
            kwargs.pop("workers")

    # BM25 k/b names
    if "k" in kwargs and "k" not in params and "bm25_k1" in params:
        kwargs["bm25_k1"] = kwargs.pop("k")
    if "b" in kwargs and "b" not in params and "bm25_b" in params:
        kwargs["bm25_b"] = kwargs.pop("b")

    # Keep only supported kwargs
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return _SketchBM25(**filtered)


# ---------- I/O helpers ----------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except Exception:
                pass
    return total


# ---------- Dataset loaders (HTTP + ir_datasets fallback) ----------
SCIFACT_CORPUS_URLS = [
    "https://raw.githubusercontent.com/allenai/scifact/master/data/corpus.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/main/data/corpus.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/master/data/release/corpus.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/main/data/release/corpus.jsonl",
]

SCIFACT_CLAIMS_URLS = [
    "https://raw.githubusercontent.com/allenai/scifact/master/data/claims.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/main/data/claims.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/master/data/release/claims.jsonl",
    "https://raw.githubusercontent.com/allenai/scifact/main/data/release/claims.jsonl",
]

QRELS_ZIP_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)


def _open_maybe_remote(path_or_url: str):
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        import urllib.request as _url

        return _url.urlopen(path_or_url)
    return open(path_or_url, "rb")


def load_jsonl_records(path_or_url: str) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    with _open_maybe_remote(path_or_url) as fh:
        for raw in fh:
            try:
                line = (
                    raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
                )
            except Exception:
                line = raw
            line = str(line).strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs


def try_load_first_jsonl(urls: List[str]) -> List[Dict[str, Any]]:
    last_err = None
    for u in urls:
        try:
            return load_jsonl_records(u)
        except Exception as e:
            last_err = e
    if last_err is not None:
        raise last_err
    return []


def load_scifact_corpus() -> List[Dict[str, str]]:
    """Return list of docs: {'_id','title','text'}. Fallback to ir_datasets if needed."""
    try:
        recs = try_load_first_jsonl(SCIFACT_CORPUS_URLS)
        docs: List[Dict[str, str]] = []
        for ex in recs:
            did = str(ex.get("doc_id") or ex.get("_id") or ex.get("id"))
            docs.append(
                {
                    "_id": did,
                    "title": ex.get("title", ""),
                    "text": ex.get("abstract", "") or ex.get("text", ""),
                }
            )
        if docs:
            return docs
    except Exception:
        pass
    # Fallback: ir_datasets beir/scifact
    try:
        import ir_datasets  # type: ignore

        irds = ir_datasets.load("beir/scifact")
        return [
            {"_id": d.doc_id, "title": d.title or "", "text": d.text or ""}
            for d in irds.docs_iter()
        ]
    except Exception as e:
        raise RuntimeError(
            "Failed to load SciFact corpus; please install ir_datasets or allow HTTP."
        ) from e


def load_scifact_claims() -> List[Dict[str, str]]:
    """Return list of claims: {'_id','text'}. Fallback to ir_datasets if needed."""
    try:
        recs = try_load_first_jsonl(SCIFACT_CLAIMS_URLS)
        out: List[Dict[str, str]] = []
        for ex in recs:
            qid = str(ex.get("id") or ex.get("_id") or ex.get("claim_id") or len(out))
            text = str(ex.get("claim") or ex.get("text") or "").strip()
            if text:
                out.append({"_id": qid, "text": text})
        if out:
            return out
    except Exception:
        pass
    # Fallback: ir_datasets
    try:
        import ir_datasets  # type: ignore

        irds = ir_datasets.load("beir/scifact/test")
        return [{"_id": q.query_id, "text": q.text} for q in irds.queries_iter()]
    except Exception as e:
        raise RuntimeError(
            "Failed to load SciFact claims; please install ir_datasets or allow HTTP."
        ) from e


def load_scifact_qrels() -> Dict[str, set]:
    """Return mapping qid -> set(doc_id). Uses BEIR scifact.zip qrels."""
    import urllib.request as _url

    with _url.urlopen(QRELS_ZIP_URL) as resp:
        data = resp.read()
    qrels: Dict[str, set] = {}
    with ZipFile(BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if "/qrels/" in n and n.endswith(".tsv")]
        path = None
        for n in names:
            if n.endswith("/test.tsv"):
                path = n
                break
        if path is None and names:
            path = names[0]
        if path is None:
            return qrels
        with zf.open(path) as fh:
            for raw in fh:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith("#") or line.lower().startswith("qid"):
                    continue
                parts = line.split()
                if len(parts) == 3:
                    qid, did, rel = parts
                else:
                    qid, _q0, did, rel = parts[0], parts[1], parts[2], parts[-1]
                try:
                    r = int(float(rel))
                except Exception:
                    r = 0
                if r > 0:
                    qrels.setdefault(str(qid), set()).add(str(did))
    return qrels


# ---------- Passages ----------
def normalize_text(s: str) -> str:
    return " ".join(s.replace("\n", " ").split())


def sliding_windows(
    tokens: List[str], window: int, stride: int
) -> Iterable[Tuple[int, List[str]]]:
    if window <= 0:
        return
    n = len(tokens)
    if n == 0:
        return
    i = 0
    while i < n:
        j = min(n, i + window)
        yield (i, tokens[i:j])
        if j == n:
            break
        i += max(1, stride)


def build_passages(
    corpus_docs: List[Dict[str, str]], passage_len: int, stride: int
) -> List[Dict[str, str]]:
    passages: List[Dict[str, str]] = []
    for ex in corpus_docs:
        did = str(ex.get("_id"))
        title = str(ex.get("title", ""))
        txt = str(ex.get("text", ""))
        if not txt:
            continue
        text_norm = normalize_text(txt)
        toks = text_norm.split()
        if passage_len <= 0:
            passages.append(
                {"doc_id": did, "passage_id": did, "title": title, "text": text_norm}
            )
        else:
            for start, tok_slice in sliding_windows(toks, passage_len, stride):
                ptxt = " ".join(tok_slice)
                passages.append(
                    {
                        "doc_id": did,
                        "passage_id": f"{did}:{start}",
                        "title": title,
                        "text": ptxt,
                    }
                )
    return passages


# ---------- Metrics ----------
def compute_metrics(
    results: List[List[Tuple[str, float]]],
    qids: List[str],
    qrels: Dict[str, set],
    k: int,
) -> Dict[str, float]:
    assert len(results) == len(qids)
    R = 0.0
    MRR = 0.0
    NDCG = 0.0
    for i, hits in enumerate(results):
        qid = str(qids[i])
        rel_docs = qrels.get(qid, set())
        if not rel_docs:
            continue
        ideal = min(len(rel_docs), k)
        idcg = (
            sum(1.0 / math.log2(1 + r) for r in range(1, ideal + 1))
            if ideal > 0
            else 1.0
        )
        found = False
        dcg = 0.0
        for rank, (pid, _score) in enumerate(hits[:k], start=1):
            did = pid.split(":", 1)[0]  # map passage -> base doc
            if did in rel_docs:
                if not found:
                    R += 1.0
                    MRR += 1.0 / rank
                    found = True
                dcg += 1.0 / math.log2(1 + rank)
        if idcg > 0:
            NDCG += dcg / idcg
    n = max(1, len(results))
    return {f"recall@{k}": R / n, f"mrr@{k}": MRR / n, f"ndcg@{k}": NDCG / n}


# ---------- Search output adapter ----------
def resolve_hit_pid(hit, idx) -> Tuple[str, float]:
    """
    Accepts a hit from idx.search(...) and returns (passage_id, score).
    Tries common shapes:
      - (int doc_idx, score) -> idx.doc_names[doc_idx]
      - (int doc_idx, score, name) -> name or doc_names[doc_idx]
      - (name, score)
      - {'id':..., 'score':...}
    """
    # dict-like
    if isinstance(hit, dict):
        pid = (
            hit.get("name")
            or hit.get("id")
            or hit.get("pid")
            or hit.get("docid")
            or hit.get("doc_id")
        )
        score = float(hit.get("score", 0.0))
        if isinstance(pid, int) and hasattr(idx, "doc_names"):
            pid = idx.doc_names[pid]
        return str(pid), score

    # tuple/list-like
    if isinstance(hit, (tuple, list)):
        if len(hit) == 3:
            a, b, c = hit
            # common: (int_idx, score, name)
            if (
                isinstance(a, int)
                and isinstance(b, (float, int))
                and isinstance(c, (str, bytes))
            ):
                name = c.decode() if isinstance(c, (bytes, bytearray)) else c
                return str(name), float(b)
            # (int_idx, name, score) variant
            if (
                isinstance(a, int)
                and isinstance(c, (float, int))
                and isinstance(b, (str, bytes))
            ):
                name = b.decode() if isinstance(b, (bytes, bytearray)) else b
                return str(name), float(c)
        if len(hit) >= 2:
            a, b = hit[0], hit[1]
            # (int_idx, score)
            if (
                isinstance(a, int)
                and isinstance(b, (float, int))
                and hasattr(idx, "doc_names")
            ):
                return str(idx.doc_names[a]), float(b)
            # (name, score)
            if isinstance(a, (str, bytes)) and isinstance(b, (float, int)):
                name = a.decode() if isinstance(a, (bytes, bytearray)) else a
                return str(name), float(b)

    # fallback: try index map if first element int
    try:
        a = hit[0]
        if isinstance(a, int) and hasattr(idx, "doc_names"):
            return str(idx.doc_names[a]), float(hit[1])
    except Exception:
        pass

    # last resort: stringy
    return (str(hit), 0.0)


# ---------- Main ----------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="SciFact retrieval with SketchBM25 (compat)"
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", choices=["bm25", "tfidf"], default="bm25")
    ap.add_argument("--sidf", choices=["cms", "cs"], default="cms")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--epsilon", type=float, default=0.01)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--k", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--passage_len", type=int, default=300)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument(
        "--cosine", action="store_true", help="Use cosine/IP metric (default)"
    )
    ap.add_argument("--l2", action="store_true", help="Use L2 metric")
    ap.add_argument(
        "--no_faiss", action="store_true", help="Disable FAISS even if available"
    )
    ap.add_argument(
        "--save_hits", action="store_true", help="Write raw hits per query to JSONL"
    )
    args = ap.parse_args(argv)

    ensure_dir(args.out_dir)

    # 1) Load datasets
    print("Loading SciFact corpus…")
    corpus = load_scifact_corpus()
    print(f"Loaded corpus docs: {len(corpus)}")
    print("Building passages…")
    passages = build_passages(corpus, passage_len=args.passage_len, stride=args.stride)
    print(f"Passages: {len(passages)}")

    print("Loading SciFact claims…")
    claims = load_scifact_claims()
    qids = [c["_id"] for c in claims]
    qtexts = [c["text"] for c in claims]
    print(f"Loaded claims (queries): {len(claims)}")

    print("Loading SciFact qrels…")
    qrels = load_scifact_qrels()
    print(f"Qrels queries with relevance: {len(qrels)}")

    # 2) Build index
    metric = "cosine"
    if args.l2:
        metric = "l2"

    # Optionally disable FAISS by pretending it's not present
    if args.no_faiss:
        try:
            _lib_mod.faiss = None  # type: ignore
        except Exception:
            pass

    idx = SketchBM25_compat(
        model=args.model,
        sidf_mode=args.sidf,
        epsilon=args.epsilon,
        delta=args.delta,
        k=args.k,
        b=args.b,
        dim=args.dim,
        metric=metric,
        workers=args.workers,
    )

    # Compose (name, text) pairs. Include title for more signal.
    pairs = []
    for p in passages:
        pid = p["passage_id"]
        title = p.get("title", "")
        text = p.get("text", "")
        pairs.append((pid, (title + "\n" + text).strip()))

    print("Indexing…")
    t_build = time.time()
    # fit_iter vs fit support
    if hasattr(idx, "fit_iter"):
        idx.fit_iter(pairs)
    elif hasattr(idx, "fit"):
        idx.fit(pairs)
    else:
        raise RuntimeError("SketchBM25 instance has neither fit_iter nor fit.")
    build_secs = time.time() - t_build
    docs_per_sec = len(passages) / max(1e-9, build_secs)

    # Save index if available
    idx_path = os.path.join(args.out_dir, "index")
    try:
        idx.save(idx_path)
    except Exception:
        # Some versions use dump(), save_index(), etc.
        for meth in ["dump", "save_index", "serialize", "store"]:
            if hasattr(idx, meth):
                getattr(idx, meth)(idx_path)
                break
    size_gb = dir_size_bytes(idx_path) / (1024**3) if os.path.exists(idx_path) else None

    # 3) Retrieve
    print("Retrieving…")
    top_k = int(args.top_k)
    all_results: List[List[Tuple[str, float]]] = []
    latencies = []
    hits_out = None
    if args.save_hits:
        hits_out = open(os.path.join(args.out_dir, "hits.jsonl"), "w", encoding="utf-8")
    for qi, q in enumerate(qtexts):
        t_q = time.time()
        # Variant search APIs: search(text, k=), search_k(text, k), search_n(text, top_k)
        hits = None
        for meth in ["search", "search_k", "search_n"]:
            if hasattr(idx, meth):
                try:
                    hits = (
                        getattr(idx, meth)(q, k=top_k)
                        if meth == "search"
                        else getattr(idx, meth)(q, top_k)
                    )
                    break
                except TypeError:
                    # try without keyword
                    hits = getattr(idx, meth)(q, top_k)
                    break
        if hits is None:
            raise RuntimeError(
                "SketchBM25 index has no usable search method (search/search_k/search_n)."
            )

        latencies.append((time.time() - t_q) * 1000.0)

        # Normalize to list[(pid, score)]
        norm_hits: List[Tuple[str, float]] = []
        for h in hits:
            pid, score = resolve_hit_pid(h, idx)
            norm_hits.append((pid, score))

        all_results.append(norm_hits)
        if hits_out:
            rec = {
                "qid": qids[qi],
                "query": q,
                "hits": [{"pid": pid, "score": score} for pid, score in norm_hits],
            }
            hits_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if (qi + 1) % 50 == 0 or (qi + 1) == len(qtexts):
            print(f"  {qi+1}/{len(qtexts)} queries processed")

    if hits_out:
        hits_out.close()

    p95_ms = (
        float(np.percentile(np.asarray(latencies, dtype=np.float32), 95))
        if latencies
        else None
    )

    # 4) Metrics
    metrics = compute_metrics(all_results, qids, qrels, k=top_k)

    # 5) Report
    report = {
        "experiment": {"name": "scifact-skbm25", "task": "retrieval", "lang": "en"},
        "index": {
            "method": "sketch-bm25",
            "model": args.model,
            "sidf": args.sidf,
            "dim": args.dim,
            "epsilon": args.epsilon,
            "delta": args.delta,
            "k": args.k,
            "b": args.b,
            "metric": metric,
            "workers": args.workers,
            "build_time_s": build_secs,
            "docs_per_sec": docs_per_sec,
            "index_size_gb": size_gb,
        },
        "retriever": {
            "top_k": top_k,
            "p95_ms": p95_ms,
            "metrics": metrics,
        },
    }

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, "retrieval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Results ===")
    print(json.dumps(report, indent=2))
    print(f"Saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
