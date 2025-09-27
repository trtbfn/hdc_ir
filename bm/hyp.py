#!/usr/bin/env python3
"""
SciFact Hyperdimensional Retrieval with torchhd (MAP) — compat loader/metrics
-----------------------------------------------------------------------------
Implements MAP-style hyperdimensional encoding using **torchhd** operators
(`bind`, `bundle`, `permute`, `normalize`) and evaluates retrieval on
SciFact using the same *loading, passage building, and metrics* strategy as
`scifact_skbm25_compat.py`.

This script builds two representations from the same accumulators:
  1) **Binary**: sign(acc) → packed bits (Hamming search)
  2) **Bipolar**: sign(acc) as int8 ±1 (dot-product search)

It reports Recall@K / MRR@K / NDCG@K, along with memory figures in bytes.

Usage:
  pip install torch torchhd numpy
  # optional: ir_datasets as a fallback if HTTP fails

  python scifact_hdx_torchhd_compat.py \
    --out_dir ./runs/scifact_hdx_torchhd \
    --dim 8192 --ngram 3 --top_k 10 --passage_len 300 --stride 100 --seed 42 \
    --repr binary bipolar --save_index

Notes:
- Encoding is **character-level** MAP with rotate-by-1 permutation for order.
- Binding is element-wise multiplication (MAPTensor.bind), bundling is sum
  (MAPTensor.bundle). Final vectors are normalized to ±1 for storage.
- For speed and simplicity the implementation computes each n-gram vector and
  bundles it; a rolling update variant is also provided and enabled by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zipfile import ZipFile

import numpy as np

try:
    import torch
    import torchhd as thd
except Exception as e:
    raise RuntimeError(
        "This script requires torch and torchhd. Install with: pip install torch torchhd"
    ) from e

# ----------------------------
# I/O helpers
# ----------------------------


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


# ----------------------------
# Dataset loaders (HTTP + ir_datasets fallback) — same strategy as scifact_skbm25_compat
# ----------------------------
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
    """Return list of docs: {'_id','title','text'} with HTTP first, then ir_datasets fallback."""
    try:
        recs = try_load_first_jsonl(SCIFACT_CORPUS_URLS)
        docs: List[Dict[str, str]] = []
        for ex in recs:
            did = str(ex.get("doc_id") or ex.get("_id") or ex.get("id"))
            text = ex.get("abstract", "")
            if isinstance(text, list):
                parts = []
                for a in text:
                    if isinstance(a, str):
                        parts.append(a)
                    elif isinstance(a, dict) and "text" in a:
                        parts.append(str(a["text"]))
                text = " ".join(parts)
            docs.append(
                {
                    "_id": did,
                    "title": ex.get("title", ""),
                    "text": text or ex.get("text", ""),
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
    """Return list of claims: {'_id','text'} with HTTP first, then ir_datasets fallback."""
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


# ----------------------------
# Passages & metrics — same logic as scifact_skbm25_compat
# ----------------------------


def normalize_spaces(s: str) -> str:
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
        text_norm = normalize_spaces(txt)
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
            did = pid.split(":", 1)[0]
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


# ----------------------------
# Hyperdimensional (MAP) encoder — torchhd implementation
# ----------------------------
ALPHABET = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [" "]


def normalize_text_for_map(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class MapEncoder:
    dim: int
    seed: int = 42
    use_rolling: bool = True

    def __post_init__(self):
        self._label_cache: Dict[str, thd.MAPTensor] = {}

    def _symbol_vec(self, symbol: str) -> thd.MAPTensor:
        if symbol not in self._label_cache:
            # Deterministic per symbol using a symbol-specific generator
            h = hashlib.blake2b(
                symbol.encode("utf-8"), digest_size=16, person=b"symvec"
            ).digest()
            s_int = int.from_bytes(h, "big") ^ self.seed
            g = torch.Generator()
            g.manual_seed(s_int & 0xFFFFFFFF)
            v = thd.MAPTensor.random(1, self.dim, generator=g)[0]  # shape (dim,)
            self._label_cache[symbol] = v
        return self._label_cache[symbol]

    def encode(self, text: str, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (accumulator float32, bipolar int8 ±1) using MAP ops."""
        t = normalize_text_for_map(text)
        if len(t) < n:
            t = (t + " " * n)[:n]

        # Build initial n-gram
        v = self._symbol_vec(t[0]).clone()
        for k in range(1, n):
            v = v.permute(1)  # rotate by 1
            v = v.bind(self._symbol_vec(t[k]))

        acc = v.to(dtype=torch.float32)

        if self.use_rolling:
            # Rolling update: unbind head, permute, bind tail
            for i in range(n, len(t)):
                head = self._symbol_vec(t[i - n])
                tail = self._symbol_vec(t[i])
                v = v.bind(head)  # unbind
                v = v.permute(1)
                v = v.bind(tail)
                acc = thd.bundle(acc, v)  # elementwise sum
        else:
            # Slower reference: recompute each n-gram from scratch
            for i in range(1, len(t) - n + 1):
                g = self._symbol_vec(t[i]).clone()
                for k in range(1, n):
                    g = g.permute(1).bind(self._symbol_vec(t[i + k]))
                acc = thd.bundle(acc, g)

        # Bipolar ±1 via normalize; Binary via sign
        bipolar = acc.clone().normalize().to(torch.int8)
        return acc, bipolar


# ----------------------------
# Index build & retrieval
# ----------------------------
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def build_indexes(texts: List[str], dim: int, n: int, seed: int) -> Dict[str, Any]:
    enc = MapEncoder(dim=dim, seed=seed, use_rolling=True)
    accs: List[np.ndarray] = []
    bipolars: List[np.ndarray] = []

    for txt in texts:
        acc, bipolar = enc.encode(txt, n)
        accs.append(acc.detach().cpu().numpy())  # float32
        bipolars.append(bipolar.detach().cpu().numpy())  # int8 ±1

    accs_np = np.stack(accs, axis=0)  # (N, D) float32
    bip_np = np.stack(bipolars, axis=0).astype(np.int8)  # (N, D) int8

    # Binary: sign(acc) packed as bits
    bits_bool = accs_np >= 0
    packed = np.packbits(bits_bool, axis=1)  # (N, D/8) uint8

    mem = {
        "binary_bytes": int(packed.nbytes),
        "bipolar_bytes": int(bip_np.nbytes),
        "bytes_per_binary_vector": int(packed.shape[1]),
        "bytes_per_bipolar_vector": int(bip_np.shape[1]),
    }

    return {
        "accs": accs_np,
        "binary_packed": packed,
        "bipolars": bip_np,
        "mem": mem,
    }


def hamming_distance_bytes(qb: np.ndarray, Db: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(Db, qb)
    counts = POPCOUNT[xor]
    return counts.sum(axis=1, dtype=np.int32)


def retrieve_binary(
    index: Dict[str, Any], query_text: str, D: int, N: int, SEED: int, topk: int
) -> List[Tuple[int, int]]:
    # Reuse encoder for query (deterministic labels by seed)
    enc = MapEncoder(dim=D, seed=SEED, use_rolling=True)
    _, q_bip = enc.encode(query_text, N)
    q_bits_bool = q_bip.detach().cpu().numpy() >= 0
    qb = np.packbits(q_bits_bool.astype(np.uint8))
    dists = hamming_distance_bytes(qb, index["binary_packed"])  # (N,)
    sim = D - dists
    order = np.argsort(-sim, kind="stable")[:topk]
    return [(int(i), int(sim[i])) for i in order]


def retrieve_bipolar(
    index: Dict[str, Any], query_text: str, D: int, N: int, SEED: int, topk: int
) -> List[Tuple[int, int]]:
    enc = MapEncoder(dim=D, seed=SEED, use_rolling=True)
    _, q_bip = enc.encode(query_text, N)
    q = q_bip.to(dtype=torch.int32).view(-1)  # (D,)
    Db = torch.from_numpy(index["bipolars"].astype(np.int32))  # (N, D)
    sims = (Db @ q).numpy()
    order = np.argsort(-sims, kind="stable")[:topk]
    return [(int(i), int(sims[i])) for i in order]


# ----------------------------
# CLI / main
# ----------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="SciFact hyperdimensional (torchhd MAP) retrieval — compat loader/metrics"
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dim", type=int, default=8192, help="Hyperdimensional size D")
    ap.add_argument("--ngram", type=int, default=3, help="MAP n-gram length")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--passage_len", type=int, default=300)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument(
        "--repr",
        nargs="+",
        choices=["binary", "bipolar"],
        default=["binary", "bipolar"],
        help="Which representations to evaluate",
    )
    ap.add_argument(
        "--save_index",
        action="store_true",
        help="Save index arrays to disk to report on-disk size",
    )
    ap.add_argument(
        "--save_hits", action="store_true", help="Write raw hits per query to JSONL"
    )
    return ap.parse_args()


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args()
    ensure_dir(args.out_dir)

    # 1) Load SciFact data (HTTP with ir_datasets fallback)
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

    # 2) Build hyperdimensional indexes via torchhd
    D = int(args.dim)
    N = int(args.ngram)
    SEED = int(args.seed)

    pair_names: List[str] = []
    pair_texts: List[str] = []
    for p in passages:
        pid = p["passage_id"]
        title = p.get("title", "")
        text = p.get("text", "")
        pair_names.append(pid)
        pair_texts.append((title + "\n" + text).strip())

    print("Indexing (torchhd MAP)…")
    t_build = time.time()
    index = build_indexes(pair_texts, D, N, SEED)
    build_secs = time.time() - t_build
    docs_per_sec = len(pair_texts) / max(1e-9, build_secs)

    # Optionally save to disk for size reporting
    sizes_gb: Dict[str, Optional[float]] = {"binary": None, "bipolar": None}
    if args.save_index:
        idx_dir = os.path.join(args.out_dir, "index")
        ensure_dir(idx_dir)
        try:
            np.save(
                os.path.join(idx_dir, "binary_packed.npy"), index["binary_packed"]
            )  # packed bits
            sizes_gb["binary"] = os.path.getsize(
                os.path.join(idx_dir, "binary_packed.npy")
            ) / (1024**3)
        except Exception:
            pass
        try:
            np.save(os.path.join(idx_dir, "bipolars.npy"), index["bipolars"])  # int8 ±1
            sizes_gb["bipolar"] = os.path.getsize(
                os.path.join(idx_dir, "bipolars.npy")
            ) / (1024**3)
        except Exception:
            pass

    # 3) Retrieve & evaluate
    top_k = int(args.top_k)
    all_metrics: Dict[str, Dict[str, float]] = {}

    if "binary" in args.repr:
        print("Retrieving (binary)…")
        all_results_bin: List[List[Tuple[str, float]]] = []
        for q in qtexts:
            hits = retrieve_binary(index, q, D, N, SEED, top_k)
            res = [(pair_names[i], float(score)) for (i, score) in hits]
            all_results_bin.append(res)
        metrics_bin = compute_metrics(all_results_bin, qids, qrels, k=top_k)
        all_metrics["binary"] = metrics_bin

    if "bipolar" in args.repr:
        print("Retrieving (bipolar)…")
        all_results_bip: List[List[Tuple[str, float]]] = []
        for q in qtexts:
            hits = retrieve_bipolar(index, q, D, N, SEED, top_k)
            res = [(pair_names[i], float(score)) for (i, score) in hits]
            all_results_bip.append(res)
        metrics_bip = compute_metrics(all_results_bip, qids, qrels, k=top_k)
        all_metrics["bipolar"] = metrics_bip

    # 4) Memory report (in-memory)
    mem = index["mem"]

    # 5) Report
    report = {
        "experiment": {
            "name": "scifact-hdx-torchhd",
            "task": "retrieval",
            "lang": "en",
        },
        "index": {
            "method": "hyperdimensional-map-torchhd",
            "dim": D,
            "ngram": N,
            "seed": SEED,
            "build_time_s": build_secs,
            "docs_per_sec": docs_per_sec,
            "in_memory": {
                "binary_total_bytes": mem["binary_bytes"],
                "bipolar_total_bytes": mem["bipolar_bytes"],
                "bytes_per_binary_vector": mem["bytes_per_binary_vector"],
                "bytes_per_bipolar_vector": mem["bytes_per_bipolar_vector"],
            },
            "on_disk_gb": sizes_gb,
        },
        "retriever": {
            "top_k": top_k,
            "metrics": all_metrics,
        },
    }

    out_path = os.path.join(args.out_dir, "retrieval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Results ===")
    print(json.dumps(report, indent=2))
    print(f"Saved to {out_path}")
    return 0


if __name__ == "__main__":
    # Intentionally not auto-executed on import; use CLI to run.
    raise SystemExit(main())
