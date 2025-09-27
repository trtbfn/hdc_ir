"""
Single-file BM25 index (no dense hashing, no FAISS):
- Builds a classic inverted index over (term -> postings of doc_ids & term-freqs)
- Parallel tokenization/build
- BM25 scoring at query time (vectorized NumPy)
- Optional CMS/CS sketches for *approximate* IDF (default: exact DF from postings)

Usage
-----
from skbm25_single_file import SketchBM25

# Build from a directory of .txt files
i = SketchBM25(k=1.2, b=0.75, workers=8)
i.fit_dir("/path/to/txt_dir")
print(i.search("count-min sketch parallel bm25", k=10))

i.save("/tmp/bm25_idx")
j = SketchBM25.load("/tmp/bm25_idx")

# Build from an iterable of (doc_name, text)
# i.fit_iter([("doc1", "hello world"), ("doc2", "world of bm25")])
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np

# ---------------------------
# Tokenization / stopwords
# ---------------------------
_TOKEN_PATTERN = re.compile(r"\W+")
_DEFAULT_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "else",
    "for",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "as",
    "it",
    "that",
    "this",
    "with",
    "from",
    "not",
    "can",
    "could",
    "should",
    "would",
    "will",
    "just",
    "so",
    "do",
    "does",
    "did",
    "have",
    "has",
    "had",
    "you",
    "i",
    "we",
    "they",
    "he",
    "she",
    "them",
    "him",
    "her",
    "my",
    "your",
    "our",
    "their",
}


class Tokenizer:
    def __init__(
        self,
        lowercase: bool = True,
        stopwords: Optional[set[str]] = None,
        min_len: int = 2,
    ):
        self.lowercase = lowercase
        self.stopwords = stopwords
        self.min_len = min_len

    def __call__(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        toks = [t for t in _TOKEN_PATTERN.split(text) if t]
        if self.min_len > 1:
            toks = [t for t in toks if len(t) >= self.min_len]
        if self.stopwords:
            sw = self.stopwords
            toks = [t for t in toks if t not in sw]
        return toks


# ---------------------------
# Optional Count-Min / CountSketch (for sketch IDF)
# ---------------------------
ModelCateg = Literal["bm25", "tfidf"]
SIDFMode = Literal["none", "cms", "cs"]


class CMS:
    def __init__(self, rows: int, cols: int, seeds: List[int]):
        if len(seeds) < rows or len(set(seeds)) != len(seeds):
            raise ValueError("Invalid CMS seeds")
        self.r, self.c, self.seeds = rows, cols, seeds[:rows]
        self.mat = np.zeros((rows, cols), dtype=np.uint32)

    def update(self, s: str, n: int = 1) -> None:
        for r in range(self.r):
            h = (hash((self.seeds[r], s)) & 0xFFFFFFFF) % self.c
            self.mat[r, h] += n

    def query(self, s: str) -> float:
        m = np.inf
        for r in range(self.r):
            h = (hash((self.seeds[r], s)) & 0xFFFFFFFF) % self.c
            v = self.mat[r, h]
            if v < m:
                m = v
        return float(0 if m is np.inf else m)

    @staticmethod
    def compute_width_depth(eps: float, delta: float) -> Tuple[int, int]:
        w = math.ceil(math.e / max(1e-12, eps))
        d = math.ceil(math.log(1.0 / max(1e-12, delta)))
        return w, d


class CS:
    def __init__(
        self, rows: int, cols: int, idx_seeds: List[int], sign_seeds: List[int]
    ):
        if len(idx_seeds) < rows or len(sign_seeds) < rows:
            raise ValueError("Invalid CS seeds")
        if len(set(idx_seeds)) != len(idx_seeds) or len(set(sign_seeds)) != len(
            sign_seeds
        ):
            raise ValueError("Seeds must be distinct")
        self.r, self.c = rows, cols
        self.idx_seeds = idx_seeds[:rows]
        self.sign_seeds = sign_seeds[:rows]
        self.mat = np.zeros((rows, cols), dtype=np.int64)

    def _sign(self, s: str, r: int) -> int:
        return 1 if ((hash((self.sign_seeds[r], s)) & 1) == 0) else -1

    def update(self, s: str, n: int = 1) -> None:
        for r in range(self.r):
            h = (hash((self.idx_seeds[r], s)) & 0xFFFFFFFF) % self.c
            self.mat[r, h] += self._sign(s, r) * n

    def query(self, s: str) -> float:
        est = []
        for r in range(self.r):
            h = (hash((self.idx_seeds[r], s)) & 0xFFFFFFFF) % self.c
            est.append(self._sign(s, r) * self.mat[r, h])
        return float(np.median(est)) if est else 0.0

    @staticmethod
    def compute_width_depth(eps: float, delta: float) -> Tuple[int, int]:
        w = math.ceil(1.0 / max(1e-12, eps) ** 2)
        d = math.ceil(math.log(1.0 / max(1e-12, delta)))
        return w, d


# ---------------------------
# Inverted index structure
# ---------------------------
@dataclass
class _Doc:
    name: str
    text: str


class SketchBM25:
    def __init__(
        self,
        model: ModelCateg = "bm25",
        k: float = 1.2,
        b: float = 0.75,
        workers: int = max(1, os.cpu_count() or 4),
        tokenizer: Optional[Tokenizer] = None,
        stopwords: Optional[set[str]] = _DEFAULT_STOPWORDS,
        lowercase: bool = True,
        min_token_len: int = 2,
        sidf_mode: SIDFMode = "none",  # 'none' = exact df from postings
        epsilon: float = 0.01,
        delta: float = 0.01,
        clamp_idf_nonneg: bool = True,
    ) -> None:
        self.model = model
        self.k = float(k)
        self.b = float(b)
        self.workers = int(max(1, workers))
        self.tokenizer = tokenizer or Tokenizer(
            lowercase=lowercase, stopwords=stopwords, min_len=min_token_len
        )
        self.sidf_mode = sidf_mode
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.clamp_idf_nonneg = bool(clamp_idf_nonneg)
        # Built artifacts
        self.doc_names: List[str] = []
        self.doc_len: Optional[np.ndarray] = None  # int32
        self.avg_dl: float = 1.0
        self.term_vocab: List[str] = []
        self.term_to_id: Dict[str, int] = {}
        self.term_ptrs: Optional[np.ndarray] = None  # int64, length V+1
        self.post_docids: Optional[np.ndarray] = None  # int32
        self.post_tfs: Optional[np.ndarray] = None  # float32
        # Optional sketches for IDF
        self.cms: Optional[CMS] = None
        self.cs: Optional[CS] = None

    # ------------------ Fit ------------------ #
    def fit_dir(self, dir_path: str, pattern: str = ".txt") -> None:
        docs: List[_Doc] = []
        for fn in os.listdir(dir_path):
            if not fn.endswith(pattern):
                continue
            fp = os.path.join(dir_path, fn)
            if not os.path.isfile(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                docs.append(_Doc(name=fn, text=txt))
            except Exception:
                continue
        self.fit_iter(((d.name, d.text) for d in docs))

    def fit_iter(self, pairs: Iterable[Tuple[str, str]]) -> None:
        t0 = time.time()
        names: List[str] = []
        texts: List[str] = []
        for name, txt in pairs:
            names.append(str(name))
            texts.append(str(txt))
        N = len(names)
        if N == 0:
            raise ValueError("No documents")
        self.doc_names = names
        # Parallel tokenization + per-doc term frequency maps
        chunks = _chunks(list(range(N)), max(1, N // max(1, self.workers)))
        init_conf = dict(
            tokenizer_conf=dict(
                lowercase=self.tokenizer.lowercase,
                min_len=self.tokenizer.min_len,
                stopwords=(
                    list(self.tokenizer.stopwords) if self.tokenizer.stopwords else None
                ),
            )
        )
        if self.workers > 1:
            with mp.Pool(
                processes=self.workers,
                initializer=_tf_worker_init,
                initargs=(init_conf,),
            ) as pool:
                tf_batches = pool.map(
                    _tf_worker_run, [(idxs, texts) for idxs in chunks]
                )
        else:
            _tf_worker_init(init_conf)
            tf_batches = [_tf_worker_run((idxs, texts)) for idxs in chunks]
        # Merge TFs, build vocab & postings lists
        term_to_id: Dict[str, int] = {}
        term_vocab: List[str] = []
        postings_docs: List[List[int]] = []  # per term-id
        postings_tfs: List[List[float]] = []  # per term-id
        doc_len = np.zeros(N, dtype=np.int32)
        # Optional sketches for IDF
        if self.sidf_mode != "none":
            if self.sidf_mode == "cms":
                w, d = CMS.compute_width_depth(self.epsilon, self.delta)
                seeds = _distinct_seeds(d)
                cms = CMS(rows=d, cols=w, seeds=seeds)
                self.cms = cms
            else:
                w, d = CS.compute_width_depth(self.epsilon, self.delta)
                idx_seeds = _distinct_seeds(d)
                sign_seeds = _distinct_seeds(d)
                cs = CS(rows=d, cols=w, idx_seeds=idx_seeds, sign_seeds=sign_seeds)
                self.cs = cs
        # Merge
        for batch in tf_batches:
            for doc_idx, dl, tf_map in batch:
                doc_len[doc_idx] = int(dl)
                for term, tf in tf_map.items():
                    if term not in term_to_id:
                        tid = len(term_vocab)
                        term_to_id[term] = tid
                        term_vocab.append(term)
                        postings_docs.append([])
                        postings_tfs.append([])
                    else:
                        tid = term_to_id[term]
                    postings_docs[tid].append(doc_idx)
                    postings_tfs[tid].append(float(tf))
                    # update sketch once per doc presence (df proxy)
                    if self.cms is not None:
                        self.cms.update(term, 1)
                    if self.cs is not None:
                        self.cs.update(term, 1)
        self.doc_len = doc_len
        self.avg_dl = float(doc_len.mean()) if N else 1.0
        self.term_vocab = term_vocab
        self.term_to_id = term_to_id
        # Flatten postings to CSR-like arrays
        V = len(term_vocab)
        ptrs = np.zeros(V + 1, dtype=np.int64)
        total = 0
        for i in range(V):
            total += len(postings_docs[i])
            ptrs[i + 1] = total
        docids = np.zeros(total, dtype=np.int32)
        tfs = np.zeros(total, dtype=np.float32)
        for i in range(V):
            a, b = ptrs[i], ptrs[i + 1]
            if a == b:
                continue
            docids[a:b] = np.asarray(postings_docs[i], dtype=np.int32)
            tfs[a:b] = np.asarray(postings_tfs[i], dtype=np.float32)
        self.term_ptrs = ptrs
        self.post_docids = docids
        self.post_tfs = tfs
        t1 = time.time()
        print(
            f"[SketchBM25] Built inverted index: N={N}, V={V}, postings={len(docids)} in {t1 - t0:.2f}s"
        )

    # ------------------ Search ------------------ #
    def search(self, query: str, k: int = 10) -> List[Tuple[int, float, str]]:
        if (
            self.term_ptrs is None
            or self.post_docids is None
            or self.post_tfs is None
            or self.doc_len is None
        ):
            raise RuntimeError("Index not ready. Call fit_* or load().")
        toks = self.tokenizer(query)
        if not toks:
            return []
        # unique terms only (BM25 commonly uses idf * tf(D,t) without tf in query)
        terms = sorted(set(toks))
        scores: Dict[int, float] = {}
        N = len(self.doc_names)
        avg_dl = self.avg_dl
        k1 = self.k
        b = self.b
        for term in terms:
            tid = self.term_to_id.get(term)
            if tid is None:
                continue
            a, bptr = int(self.term_ptrs[tid]), int(self.term_ptrs[tid + 1])
            if a == bptr:
                continue
            df = bptr - a
            # IDF
            if self.sidf_mode == "cms" and self.cms is not None:
                df_est = max(1.0, self.cms.query(term))
                idf = math.log((N - df_est + 0.5) / (df_est + 0.5))
            elif self.sidf_mode == "cs" and self.cs is not None:
                df_est = max(1.0, self.cs.query(term))
                idf = math.log((N - df_est + 0.5) / (df_est + 0.5))
            else:
                idf = math.log((N - df + 0.5) / (df + 0.5))
            if self.clamp_idf_nonneg and idf < 0.0:
                idf = 0.0
            # Slice
            dids = self.post_docids[a:bptr]
            tfs = self.post_tfs[a:bptr]
            dls = self.doc_len[dids]
            denom = tfs + k1 * (1.0 - b + b * (dls / max(1e-9, avg_dl)))
            incr = idf * (tfs * (k1 + 1.0)) / np.maximum(denom, 1e-9)
            for j, did in enumerate(dids):
                scores[int(did)] = scores.get(int(did), 0.0) + float(incr[j])
        if not scores:
            return []
        # Top-k
        items = list(scores.items())
        if len(items) > k:
            # partial selection
            idx = np.argpartition([-v for _, v in items], kth=k - 1)[:k]
            top = [items[i] for i in idx]
            top.sort(key=lambda x: -x[1])
        else:
            top = sorted(items, key=lambda x: -x[1])
        return [(did, float(sc), self.doc_names[did]) for did, sc in top[:k]]

    # ------------------ Save / Load ------------------ #
    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        if (
            self.term_ptrs is None
            or self.post_docids is None
            or self.post_tfs is None
            or self.doc_len is None
        ):
            raise RuntimeError("Index not ready")
        meta = {
            "model": self.model,
            "k": self.k,
            "b": self.b,
            "avg_dl": self.avg_dl,
            "doc_names": self.doc_names,
            "term_vocab": self.term_vocab,
            "sidf_mode": self.sidf_mode,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "clamp_idf_nonneg": self.clamp_idf_nonneg,
        }
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        np.savez_compressed(
            os.path.join(out_dir, "postings.npz"),
            term_ptrs=self.term_ptrs,
            post_docids=self.post_docids,
            post_tfs=self.post_tfs,
            doc_len=self.doc_len,
        )
        # Sketches (optional)
        if self.cms is not None:
            np.savez_compressed(
                os.path.join(out_dir, "cms.npz"),
                mat=self.cms.mat,
                seeds=np.asarray(self.cms.seeds, dtype=np.int64),
            )
        if self.cs is not None:
            np.savez_compressed(
                os.path.join(out_dir, "cs.npz"),
                mat=self.cs.mat,
                idx_seeds=np.asarray(self.cs.idx_seeds, dtype=np.int64),
                sign_seeds=np.asarray(self.cs.sign_seeds, dtype=np.int64),
            )

    @staticmethod
    def load(in_dir: str) -> "SketchBM25":
        with open(os.path.join(in_dir, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        idx = SketchBM25(
            model=meta.get("model", "bm25"),
            k=meta.get("k", 1.2),
            b=meta.get("b", 0.75),
            workers=1,
            sidf_mode=meta.get("sidf_mode", "none"),
            epsilon=meta.get("epsilon", 0.01),
            delta=meta.get("delta", 0.01),
            clamp_idf_nonneg=meta.get("clamp_idf_nonneg", True),
        )
        idx.avg_dl = float(meta.get("avg_dl", 1.0))
        idx.doc_names = list(meta.get("doc_names", []))
        idx.term_vocab = list(meta.get("term_vocab", []))
        idx.term_to_id = {t: i for i, t in enumerate(idx.term_vocab)}
        data = np.load(os.path.join(in_dir, "postings.npz"))
        idx.term_ptrs = data["term_ptrs"]
        idx.post_docids = data["post_docids"]
        idx.post_tfs = data["post_tfs"]
        idx.doc_len = data["doc_len"]
        # Sketches if present
        cms_path = os.path.join(in_dir, "cms.npz")
        if os.path.exists(cms_path):
            d = np.load(cms_path)
            seeds = list(map(int, d["seeds"].tolist()))
            cms = CMS(rows=d["mat"].shape[0], cols=d["mat"].shape[1], seeds=seeds)
            cms.mat[:] = d["mat"]
            idx.cms = cms
        cs_path = os.path.join(in_dir, "cs.npz")
        if os.path.exists(cs_path):
            d = np.load(cs_path)
            idx_seeds = list(map(int, d["idx_seeds"].tolist()))
            sign_seeds = list(map(int, d["sign_seeds"].tolist()))
            cs = CS(
                rows=d["mat"].shape[0],
                cols=d["mat"].shape[1],
                idx_seeds=idx_seeds,
                sign_seeds=sign_seeds,
            )
            cs.mat[:] = d["mat"]
            idx.cs = cs
        return idx


# ---------------------------
# Worker helpers
# ---------------------------
_TF_CTX: Dict[str, Any] = {}


def _tf_worker_init(conf: Dict[str, Any]) -> None:
    global _TF_CTX
    _TF_CTX = conf


def _tf_worker_run(args: Tuple[List[int], List[str]]):
    idxs, texts = args
    c = _TF_CTX
    tok = Tokenizer(**c["tokenizer_conf"])  # type: ignore
    out: List[Tuple[int, int, Dict[str, int]]] = []
    for i in idxs:
        ts = tok(texts[i])
        dl = len(ts)
        tf: Dict[str, int] = {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        out.append((i, dl, tf))
    return out


# ---------------------------
# Utilities
# ---------------------------


def _distinct_seeds(n: int) -> List[int]:
    rng = np.random.default_rng(42)
    s = set()
    out: List[int] = []
    while len(out) < n:
        x = int(rng.integers(0, 2**31 - 1))
        if x not in s:
            s.add(x)
            out.append(x)
    return out


def _chunks(indices: List[int], chunk: int) -> List[List[int]]:
    if chunk <= 0:
        chunk = 1
    return [indices[i : i + chunk] for i in range(0, len(indices), chunk)]
