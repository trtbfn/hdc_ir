from __future__ import annotations
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import os
import time
import json
import math
import mmap
import numpy as np
from collections import defaultdict

# ----------------------------- Optional CPSE ----------------------------- #
try:
    from cpse import TextCPSERunner as _TextCPSERunner, TextCPSEConfig as _TextCPSEConfig  # type: ignore
    _HAVE_CPSE = True
except Exception:
    _TextCPSERunner = None  # type: ignore
    _TextCPSEConfig = None  # type: ignore
    _HAVE_CPSE = False

# ------------------------------- Utilities ------------------------------ #

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def write_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

try:
    np_bit_count = np.bit_count  # type: ignore[attr-defined]
except AttributeError:
    def np_bit_count(x: np.ndarray) -> np.ndarray:  # fallback
        x = x.astype(np.uint64, copy=False)
        y = x - ((x >> 1) & np.uint64(0x5555555555555555))
        y = (y & np.uint64(0x3333333333333333)) + ((y >> 2) & np.uint64(0x3333333333333333))
        y = (y + (y >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((y * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8, copy=False)

# --------------------------- RU tokenization shim ------------------------ #

class RUTextCPSERunner:
    """Wraps TextCPSERunner but swaps in a RU‑friendly tokenizer for encode_doc."""
    def __init__(self, cfg: Any):
        if not _HAVE_CPSE:
            raise RuntimeError("cpse.py not available; ensure it's in PYTHONPATH")
        self.inner = _TextCPSERunner(cfg)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        import re as _re
        token_re = _re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
        toks = token_re.findall(text.lower())
        return [t for t in toks if len(t) >= 3]

    def encode_doc(self, text: str):  # returns Bitset‑like with .words (uint64 np.ndarray)
        old_tok = self.inner.tokenize
        try:
            self.inner.tokenize = RUTextCPSERunner.tokenize  # type: ignore
            return self.inner.encode_doc(text)
        finally:
            self.inner.tokenize = old_tok  # type: ignore

# ---------------------------- Inverted Index ---------------------------- #

class HDCInvertedIndex:
    """
    Memory‑efficient inverted index over CPSE bitsets (sparse binary codes).

    Key optimizations vs. naive version:
      • Streaming writes to a preallocated np.memmap to avoid O(N^2) vstack.
      • Optional persisted doc popcounts for fast Jaccard.
      • Postings stored/loaded as CSR‑like triplet (keys, offsets, values) —
        no giant dict of Python lists during retrieval.
      • Vectorized candidate scoring (bitwise & popcount) and top‑k via argpartition.
    """
    def __init__(self, dimension: int, preallocate_docs: Optional[int] = None, memmap_dir: Optional[str] = None):
        assert dimension % 64 == 0
        self.D = dimension
        self.W = dimension // 64
        self.doc_ids: List[str] = []
        self.doc_texts: List[str] = []

        # Storage for words
        self.doc_words: Optional[np.ndarray] = None              # set after load() or finalize()
        self._mm_words: Optional[np.memmap] = None               # during build
        self._mm_popc: Optional[np.memmap] = None
        self._next_row: int = 0
        if preallocate_docs is not None:
            if not memmap_dir:
                raise ValueError("memmap_dir must be provided when preallocating")
            ensure_dir(memmap_dir)
            self._mm_words = np.memmap(os.path.join(memmap_dir, "doc_words.mm"), mode="w+", dtype=np.uint64, shape=(preallocate_docs, self.W))
            self._mm_popc  = np.memmap(os.path.join(memmap_dir, "doc_popc.mm"),  mode="w+", dtype=np.uint16, shape=(preallocate_docs,))

        # Postings during build (python lists), compressed on save
        self._postings_build: Dict[int, List[int]] = defaultdict(list)
        # Loaded/compact postings
        self._post_keys: Optional[np.ndarray] = None
        self._post_offsets: Optional[np.ndarray] = None
        self._post_values: Optional[np.ndarray] = None

    # ---------------------------- Building API ---------------------------- #
    def add(self, doc_id: str, words: np.ndarray, text: Optional[str] = None) -> None:
        words = words.astype(np.uint64, copy=False)
        row = self._next_row
        if self._mm_words is not None:
            self._mm_words[row, :] = words
            if self._mm_popc is not None:
                self._mm_popc[row] = int(np_bit_count(words).sum())
        else:
            # Fallback (not recommended for large corpora)
            if self.doc_words is None:
                self.doc_words = words[None, :].copy()
            else:
                self.doc_words = np.vstack([self.doc_words, words])
        self.doc_ids.append(doc_id)
        self.doc_texts.append(text or "")
        # Build postings for set bits
        for w in range(self.W):
            val = int(words[w])
            if val == 0:
                continue
            base = w << 6
            x = val
            while x:
                lsb = x & -x
                b = (lsb.bit_length() - 1)
                bit_idx = base + b
                self._postings_build[bit_idx].append(row)
                x ^= lsb
        self._next_row += 1

    def finalize(self) -> None:
        """Attach memmaps as arrays for saving/retrieval (optional)."""
        if self._mm_words is not None:
            self.doc_words = self._mm_words

    # ----------------------------- Persistence ---------------------------- #
    def save(self, out_dir: str) -> None:
        ensure_dir(out_dir)
        # words
        assert (self.doc_words is not None) or (self._mm_words is not None)
        if self.doc_words is None:
            self.finalize()
        np.save(os.path.join(out_dir, "doc_words.npy"), self.doc_words)
        # ids / meta
        write_json(os.path.join(out_dir, "doc_ids.json"), self.doc_ids)
        try:
            write_json(os.path.join(out_dir, "doc_meta.json"), [{"id": self.doc_ids[i], "text": self.doc_texts[i]} for i in range(len(self.doc_ids))])
        except Exception:
            pass
        # popcounts (optional, speeds retrieval)
        popc_path = os.path.join(out_dir, "doc_popcnts.npy")
        if self._mm_popc is not None:
            np.save(popc_path, self._mm_popc)
        elif self.doc_words is not None:
            popc = np_bit_count(self.doc_words).sum(axis=1).astype(np.uint16, copy=False)
            np.save(popc_path, popc)
        # postings → CSR triplet
        if len(self._postings_build) == 0:
            np.save(os.path.join(out_dir, "post_keys.npy"), np.zeros(0, dtype=np.int64))
            np.save(os.path.join(out_dir, "post_offsets.npy"), np.zeros(1, dtype=np.int64))
            np.save(os.path.join(out_dir, "post_values.npy"), np.zeros(0, dtype=np.int32))
            return
        keys = np.fromiter(self._postings_build.keys(), dtype=np.int64)
        keys.sort()
        offsets = [0]
        values: List[int] = []
        for k in keys:
            lst = self._postings_build[int(k)]
            values.extend(lst)
            offsets.append(len(values))
        np.save(os.path.join(out_dir, "post_keys.npy"), keys)
        np.save(os.path.join(out_dir, "post_offsets.npy"), np.asarray(offsets, dtype=np.int64))
        np.save(os.path.join(out_dir, "post_values.npy"), np.asarray(values, dtype=np.int32))
        # free build postings
        self._postings_build.clear()

    @staticmethod
    def load(in_dir: str, mmap: bool = True) -> "HDCInvertedIndex":
        doc_ids = json.load(open(os.path.join(in_dir, "doc_ids.json"), "r", encoding="utf-8"))
        doc_words = np.load(os.path.join(in_dir, "doc_words.npy"), mmap_mode="r" if mmap else None)
        D = int(doc_words.shape[1] * 64)
        idx = HDCInvertedIndex(D)
        idx.doc_ids = list(doc_ids)
        idx.doc_texts = [""] * len(idx.doc_ids)
        meta_path = os.path.join(in_dir, "doc_meta.json")
        if os.path.exists(meta_path):
            try:
                meta = json.load(open(meta_path, "r", encoding="utf-8"))
                idx.doc_texts = [m.get("text", "") for m in meta]
            except Exception:
                pass
        idx.doc_words = doc_words
        # popcounts (precomputed if present)
        popc_path = os.path.join(in_dir, "doc_popcnts.npy")
        if os.path.exists(popc_path):
            idx._mm_popc = np.load(popc_path, mmap_mode="r" if mmap else None)
        else:
            # compute lazily on first use
            idx._mm_popc = None
        # postings compact
        idx._post_keys = np.load(os.path.join(in_dir, "post_keys.npy"), mmap_mode="r" if mmap else None)
        idx._post_offsets = np.load(os.path.join(in_dir, "post_offsets.npy"), mmap_mode="r" if mmap else None)
        idx._post_values = np.load(os.path.join(in_dir, "post_values.npy"), mmap_mode="r" if mmap else None)
        return idx

    # ------------------------------- Querying ----------------------------- #
    def _get_postings_view(self, bit_idx: int) -> np.ndarray:
        if self._post_keys is None:
            # building mode — use dict
            return np.asarray(self._postings_build.get(bit_idx, []), dtype=np.int32)
        # binary search in compact arrays
        pos = int(np.searchsorted(self._post_keys, bit_idx))
        if pos < self._post_keys.shape[0] and int(self._post_keys[pos]) == bit_idx:
            a = int(self._post_offsets[pos]); b = int(self._post_offsets[pos + 1])
            return self._post_values[a:b]
        return np.zeros(0, dtype=np.int32)

    def retrieve(self, query_words: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        if self.doc_words is None:
            return []
        query_words = query_words.astype(np.uint64, copy=False)
        # gather candidates via postings
        cand_set: set = set()
        for w in range(self.W):
            val = int(query_words[w])
            if val == 0:
                continue
            base = w << 6
            x = val
            while x:
                lsb = x & -x
                b = (lsb.bit_length() - 1)
                bit_idx = base + b
                arr = self._get_postings_view(bit_idx)
                if arr.size:
                    # set.update on numpy array uses iteration; tolist() is okay here
                    cand_set.update(arr.tolist())
                x ^= lsb
        if not cand_set:
            return []
        cands = np.fromiter(cand_set, dtype=np.int64)
        # vectorized scoring
        DW = self.doc_words[cands]  # (Nc, W)
        inter = np_bit_count(DW & query_words).sum(axis=1).astype(np.int32)
        if self._mm_popc is not None:
            d_pop = np.asarray(self._mm_popc[cands], dtype=np.int32)
        else:
            d_pop = np_bit_count(DW).sum(axis=1).astype(np.int32)
        q_pop = int(np_bit_count(query_words).sum())
        union = q_pop + d_pop - inter
        # avoid division by zero
        union = np.maximum(union, 1)
        jac = inter / union.astype(np.float32)
        if jac.size <= top_k:
            ord_idx = np.argsort(-jac)
        else:
            part = np.argpartition(-jac, top_k)[:top_k]
            ord_idx = part[np.argsort(-jac[part])]
        sel = cands[ord_idx]
        scores = jac[ord_idx]
        return [(self.doc_ids[int(ci)], float(sc)) for ci, sc in zip(sel, scores)]

# ------------------------------- Builders -------------------------------- #

# Multiprocessing encoder (streaming) that respects RU tokenizer when requested
from multiprocessing import Pool, cpu_count

_GLOBAL_RUNNER = None

def _init_worker(cfg_dict: dict, use_ru: bool):
    global _GLOBAL_RUNNER
    if not _HAVE_CPSE:
        raise RuntimeError("cpse.py not available; place it next to this script or install as module")
    cfg = _TextCPSEConfig(**cfg_dict)
    _GLOBAL_RUNNER = RUTextCPSERunner(cfg) if use_ru else _TextCPSERunner(cfg)


def _encode_one(text: str) -> np.ndarray:
    bs = _GLOBAL_RUNNER.encode_doc(text)
    return bs.words


def iter_encode_stream(texts: Sequence[str], cfg: _TextCPSEConfig, enc_workers: int, use_ru: bool, chunksize: int = 128) -> Iterable[np.ndarray]:
    if enc_workers <= 1:
        runner = RUTextCPSERunner(cfg) if use_ru else _TextCPSERunner(cfg)
        for i, doc in enumerate(texts):
            yield runner.encode_doc(doc).words
    else:
        with Pool(processes=enc_workers, initializer=_init_worker, initargs=(cfg.__dict__, use_ru)) as pool:
            for arr in pool.imap(_encode_one, texts, chunksize=chunksize):
                yield arr

# ------------------------------- Pipeline -------------------------------- #

def build_index(passages: List[Dict[str, Any]], out_index: str, params: Dict[str, Any], lang: str) -> None:
    if not _HAVE_CPSE:
        raise RuntimeError("cpse.py not available; place it next to this file or install as module")

    # ---- CPSE config (with sane defaults) ----
    D = int(params.get("dimension", 131_072))
    sparsity = float(params.get("sparsity", 0.015625))  # ~2k / 131k
    k_target = max(1, int(D * sparsity))
    k_atom = int(params.get("k_atom", 64))
    seed = int(params.get("seed", params.get("hash_seed", 123)))
    use_bi = bool(params.get("use_bigrams", True))
    use_tri = bool(params.get("use_trigrams", True))
    w_uni = float(params.get("weight_alpha_uni", 1.2))
    w_bi  = float(params.get("weight_alpha_bi", 1.6))
    w_tri = float(params.get("weight_alpha_tri", 1.8))
    w_rmax = int(params.get("weight_Rmax", 4))
    cache_size = int(params.get("sdr_cache_size", 400_000))
    enc_workers = int(params.get("enc_workers", max(1, (os.cpu_count() or 1) - 1)))

    cfg_cpse = _TextCPSEConfig(
        N=D,
        k_atom=k_atom,
        k_target=k_target,
        seed=seed,
        use_bigrams=use_bi,
        use_trigrams=use_tri,
        weight_alpha_uni=w_uni,
        weight_alpha_bi=w_bi,
        weight_alpha_tri=w_tri,
        weight_Rmax=w_rmax,
        sdr_cache_size=cache_size,
    )

    # ---- Index with disk‑backed arrays ----
    n_docs = len(passages)
    out_dir = out_index
    ensure_dir(out_dir)
    idx = HDCInvertedIndex(D, preallocate_docs=n_docs, memmap_dir=out_dir)

    # ---- Encode & build (streamed) ----
    t0 = time.time()
    texts = [p.get("text", "") for p in passages]
    ids   = [str(p["passage_id"]) for p in passages]
    use_ru = str(lang).lower().startswith("ru")

    for i, (doc_id, words) in enumerate(zip(ids, iter_encode_stream(texts, cfg_cpse, enc_workers, use_ru))):
        idx.add(doc_id, words, text=texts[i])
        if (i+1) % 1000 == 0:
            print(f"  encoded+indexed {i+1}/{n_docs}")

    # ---- Persist ----
    idx.finalize()
    idx.save(out_dir)
    write_json(os.path.join(out_dir, "meta.json"), {
        "method": "hdc",
        "lang": lang,
        "num_docs": n_docs,
        "build_s": time.time() - t0,
        "N": D,
        "k_target": k_target,
    })
    print(f"HDC index saved to {out_dir}")


def retrieve(out_index: str, queries: List[Tuple[str, str]], top_k: int, params: Dict[str, Any]) -> List[List[Tuple[str, float]]]:
    if not _HAVE_CPSE:
        raise RuntimeError("cpse.py not available; place it next to this file or install as module")

    idx = HDCInvertedIndex.load(out_index, mmap=True)
    D = int(params.get("dimension", idx.D))
    sparsity = float(params.get("sparsity", 0.015625))
    k_target = max(1, int(D * sparsity))

    cfg_cpse = _TextCPSEConfig(
        N=D,
        k_atom=int(params.get("k_atom", 64)),
        k_target=k_target,
        seed=int(params.get("seed", params.get("hash_seed", 123))),
        use_bigrams=bool(params.get("use_bigrams", True)),
        use_trigrams=bool(params.get("use_trigrams", True)),
        weight_alpha_uni=float(params.get("weight_alpha_uni", 1.2)),
        weight_alpha_bi=float(params.get("weight_alpha_bi", 1.6)),
        weight_alpha_tri=float(params.get("weight_alpha_tri", 1.8)),
        weight_Rmax=int(params.get("weight_Rmax", 4)),
        sdr_cache_size=int(params.get("sdr_cache_size", 400_000)),
    )
    # RU only if requested at higher level — default EN
    runner = RUTextCPSERunner(cfg_cpse) if str(params.get("lang", "en")).lower().startswith("ru") else _TextCPSERunner(cfg_cpse)

    results: List[List[Tuple[str, float]]] = []
    for _qid, qtext in queries:
        bs = runner.encode_doc(qtext)
        hits = idx.retrieve(bs.words, top_k=top_k)
        results.append(hits)
    return results


