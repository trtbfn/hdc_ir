"""
20 Newsgroups — CPSE (compose) + CPSD (decode) with ensembles & prototypes
=============================================================================
This script encodes 20 Newsgroups docs into **fixed‑sparsity sparse‑binary** hypervectors
using CPSE (bit‑logic + rotations; no counting). It includes:

Improvements
------------
• Stopword & short‑token filtering
• **Log‑TF replica weighting (IDF‑free)** with **per‑order alphas** (uni/bi/tri)
• LRU cache for atomic SDRs (symbol → bitset)
• Vectorized union inside CPSE (OR‑reduce of packed words)
• Multiprocessing for document encoding (one runner per worker)
• **Seed ensemble** — encode with multiple seeds and concatenate codes
• k‑NN sweep with distance weights (overlap‑based)
• **Class‑prototype classifier** (CPSE‑bundled per class) — fast, strong baseline
• UMAP on a subset using precomputed Hamming for speed

Dependencies: numpy (>=1.22), scikit‑learn, umap‑learn, matplotlib
"""
from __future__ import annotations
import re
import time
from dataclasses import dataclass
from hashlib import blake2b
from typing import Dict, Iterable, List, Sequence, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict
from multiprocessing import Pool, cpu_count

from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import umap

# ============================= Bitset utils ============================= #

# numpy.bit_count was introduced in newer NumPy versions; provide a fallback
try:
    np_bit_count = np.bit_count  # type: ignore[attr-defined]
except AttributeError:  # runtime compatibility shim
    def np_bit_count(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.uint64, copy=False)
        x = x - ((x >> 1) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
        x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8, copy=False)

@dataclass
class Bitset:
    N: int                     # total bits (must be multiple of 64)
    words: np.ndarray          # uint64 array of length N//64

    @staticmethod
    def zeros(N: int) -> "Bitset":
        assert N % 64 == 0
        return Bitset(N, np.zeros(N // 64, dtype=np.uint64))

    @staticmethod
    def from_indices(N: int, idxs: Sequence[int]) -> "Bitset":
        bs = Bitset.zeros(N)
        bs.set_indices(idxs)
        return bs

    def copy(self) -> "Bitset":
        return Bitset(self.N, self.words.copy())

    def popcount(self) -> int:
        return int(np_bit_count(self.words).sum())

    def set_indices(self, idxs: Sequence[int]) -> None:
        W = self.words
        for j in idxs:
            j %= self.N
            w = j >> 6
            b = j & 63
            W[w] |= (1 << b)

    def to_indices(self) -> np.ndarray:
        W = self.words
        out = []
        for wi, w in enumerate(W):
            if w:
                offs = np.fromiter((i for i in range(64) if (w >> i) & 1), dtype=np.int64)
                if offs.size:
                    out.append((wi << 6) + offs)
        if not out:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(out)

    def logical_and(self, other: "Bitset") -> "Bitset":
        return Bitset(self.N, np.bitwise_and(self.words, other.words))

    def logical_or(self, other: "Bitset") -> "Bitset":
        return Bitset(self.N, np.bitwise_or(self.words, other.words))

    def logical_not(self) -> "Bitset":
        return Bitset(self.N, np.bitwise_not(self.words))

    def inplace_and(self, other: "Bitset") -> None:
        np.bitwise_and(self.words, other.words, out=self.words)

    def inplace_or(self, other: "Bitset") -> None:
        np.bitwise_or(self.words, other.words, out=self.words)

    def rotate(self, r: int) -> "Bitset":
        r %= self.N
        if r == 0:
            return Bitset(self.N, self.words.copy())
        wshift = r >> 6
        bshift = r & 63
        W = self.words
        W2 = np.roll(W, wshift)
        if bshift:
            hi = (W2 << bshift) & np.uint64(0xFFFFFFFFFFFFFFFF)
            lo = np.roll(W2, 1) >> np.uint64(64 - bshift)
            out = hi | lo
        else:
            out = W2
        return Bitset(self.N, out)

# ========================== LRU cache for SDRs ========================== #

class SDRCacheLRU:
    def __init__(self, capacity: int = 300_000):
        self.capacity = capacity
        # Store compact integer indices instead of full Bitset words
        self._od: "OrderedDict[Tuple[int,int,Tuple[str,...]], np.ndarray]" = OrderedDict()

    def get(self, key: Tuple[int,int,Tuple[str,...]]) -> Optional[np.ndarray]:
        v = self._od.get(key)
        if v is not None:
            self._od.move_to_end(key)
        return v

    def put(self, key: Tuple[int,int,Tuple[str,...]], val: np.ndarray) -> None:
        self._od[key] = val
        self._od.move_to_end(key)
        if len(self._od) > self.capacity:
            self._od.popitem(last=False)

# ===================== Atomic SDRs (k‑hot via hashing) ================== #

class AtomicSDRFactory:
    def __init__(self, N: int, k_atom: int, seed: int = 0, namespace: str = "ng", cache: Optional[SDRCacheLRU]=None) -> None:
        assert N % 64 == 0
        self.N = N
        self.k = k_atom
        self.base_key = int(seed).to_bytes(8, 'little')
        self.ns = namespace
        self.cache = cache

    def _prf(self, key: bytes, data: bytes, out: int = 16) -> bytes:
        return blake2b(data, key=key, digest_size=out).digest()

    def indices(self, symbol: Sequence[str], replica: int = 0) -> List[int]:
        key_tuple = tuple(symbol)
        cache_key = (hash(self.ns), int(replica), key_tuple)
        if self.cache is not None:
            hit = self.cache.get(cache_key)
            if hit is not None:
                # Cached compact indices
                return hit.tolist()
        # per‑replica key so replicas diversify bits
        key_rep = int.from_bytes(self.base_key, 'little') + replica
        key_rep = int(key_rep).to_bytes(8, 'little')
        idxs: List[int] = []
        seen = set()
        c = 0
        key = (self.ns + ":" + "|".join(symbol)).encode()
        while len(idxs) < self.k:
            h = self._prf(key_rep, key + b"#" + c.to_bytes(4, 'little'), 16)
            j = int.from_bytes(h[:8], 'little') % self.N
            if j not in seen:
                seen.add(j)
                idxs.append(j)
            c += 1
        if self.cache is not None:
            self.cache.put(cache_key, np.asarray(idxs, dtype=np.int32))
        return idxs

    def vector(self, symbol: Sequence[str], replica: int = 0) -> Bitset:
        return Bitset.from_indices(self.N, self.indices(symbol, replica))

# ============================= CPSE bundler ============================= #

@dataclass
class CPSEConfig:
    N: int
    k_target: int                 # desired # of ones in final vector
    add_shifts: Tuple[int, ...] = (1, 7, 13)
    sub_shifts: Tuple[int, ...] = (3, 11, 17)
    max_add_iters: int = 6
    max_sub_iters: int = 6
    seed: int = 0                 # for deterministic priorities (finalize)

class CPSEBundler:
    def __init__(self, cfg: CPSEConfig) -> None:
        assert cfg.N % 64 == 0
        self.cfg = cfg
        self.pri = self._precompute_priorities(cfg.N, cfg.seed)

    @staticmethod
    def _precompute_priorities(N: int, seed: int) -> np.ndarray:
        pri = np.empty(N, dtype=np.float32)
        key = int(seed).to_bytes(8, 'little')
        for j in range(N):
            h = blake2b(f"pri:{j}".encode(), key=key, digest_size=8).digest()
            x = int.from_bytes(h, 'little') & ((1<<53)-1)
            pri[j] = x / float(1<<53)
        return pri

    def _union_vectorized(self, parts: List[Bitset]) -> Bitset:
        if not parts:
            return Bitset.zeros(self.cfg.N)
        # Iterative in-place OR to avoid stacking all parts into memory
        W = self.cfg.N // 64
        acc = np.zeros(W, dtype=np.uint64)
        for p in parts:
            np.bitwise_or(acc, p.words, out=acc)
        return Bitset(self.cfg.N, acc)

    def _pop(self, bs: Bitset) -> int:
        return bs.popcount()

    def _exact_keep_k(self, bs: Bitset, k: int) -> Bitset:
        idxs = bs.to_indices()
        if idxs.size <= k:
            return bs
        pvals = self.pri[idxs]
        keep = np.argpartition(pvals, k)[:k]
        kept = idxs[keep]
        return Bitset.from_indices(self.cfg.N, kept.tolist())

    def _exact_add_to_k(self, bs: Bitset, k: int, mask: Bitset) -> Bitset:
        need = k - self._pop(bs)
        if need <= 0:
            return bs
        cand = np.setdiff1d(mask.to_indices(), bs.to_indices(), assume_unique=False)
        if cand.size == 0:
            return bs
        pvals = self.pri[cand]
        if need >= pvals.size:
            take = cand
        else:
            take = cand[np.argpartition(pvals, need)[:need]]
        out = bs.copy()
        out.set_indices(take.tolist())
        return out

    def bundle(self, parts: List[Bitset]) -> Bitset:
        C = self._union_vectorized(parts)
        N = self.cfg.N
        kT = self.cfg.k_target
        Y = C.copy()
        # Additive phase: grow
        add_iters = 0
        while self._pop(Y) < kT and add_iters < self.cfg.max_add_iters:
            for s in self.cfg.add_shifts:
                grown = C.rotate(s).logical_and(C.rotate((2*s) % N))
                Y.inplace_or(grown)
                if self._pop(Y) >= kT:
                    break
            add_iters += 1
        # Substructive phase: thin
        sub_iters = 0
        while self._pop(Y) > kT and sub_iters < self.cfg.max_sub_iters:
            for s in self.cfg.sub_shifts:
                Y.inplace_and(Y.rotate(s))
                if self._pop(Y) <= kT:
                    break
            sub_iters += 1
        # Finalize exactly kT with deterministic priorities
        curr = self._pop(Y)
        if curr > kT:
            Y = self._exact_keep_k(Y, kT)
        elif curr < kT:
            Y = self._exact_add_to_k(Y, kT, C)
        return Y

# ============================== Text runner ============================= #

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

@dataclass
class TextCPSEConfig:
    N: int = 131_072           # bits (multiple of 64)
    k_atom: int = 64           # ones per atomic SDR
    k_target: int = 2_048      # ones in final document (~1.56%)
    seed: int = 123
    use_bigrams: bool = True
    use_trigrams: bool = True
    # frequency weighting (IDF‑free)
    weight_alpha_uni: float = 1.2
    weight_alpha_bi:  float = 1.6
    weight_alpha_tri: float = 1.8
    weight_Rmax: int = 4
    # caching
    sdr_cache_size: int = 150_000

class TextCPSERunner:
    def __init__(self, cfg: TextCPSEConfig):
        self.cfg = cfg
        self.cache = SDRCacheLRU(cfg.sdr_cache_size)
        self.atom_uni = AtomicSDRFactory(cfg.N, cfg.k_atom, seed=cfg.seed,   namespace="ng1", cache=self.cache)
        self.atom_bi  = AtomicSDRFactory(cfg.N, cfg.k_atom, seed=cfg.seed+1, namespace="ng2", cache=self.cache)
        self.atom_tri = AtomicSDRFactory(cfg.N, cfg.k_atom, seed=cfg.seed+2, namespace="ng3", cache=self.cache)
        self.bundler = CPSEBundler(CPSEConfig(N=cfg.N, k_target=cfg.k_target, seed=cfg.seed))

    @staticmethod
    def tokenize(text: str) -> List[str]:
        toks = TOKEN_RE.findall(text.lower())
        return [t for t in toks if len(t) >= 3 and t not in ENGLISH_STOP_WORDS]

    def ngram_counts(self, toks: Sequence[str]) -> Dict[Tuple[str,...], int]:
        counts: Dict[Tuple[str,...], int] = {}
        L = len(toks)
        for n in (1, 2, 3):
            if n==2 and not self.cfg.use_bigrams: continue
            if n==3 and not self.cfg.use_trigrams: continue
            if L < n: continue
            for i in range(L - n + 1):
                tup = tuple(toks[i:i+n])
                counts[tup] = counts.get(tup, 0) + 1
        return counts

    def _factory_for_order(self, n: int) -> AtomicSDRFactory:
        return self.atom_uni if n==1 else (self.atom_bi if n==2 else self.atom_tri)

    def _alpha_for_order(self, n: int) -> float:
        return self.cfg.weight_alpha_uni if n==1 else (self.cfg.weight_alpha_bi if n==2 else self.cfg.weight_alpha_tri)

    def encode_doc(self, text: str) -> Bitset:
        toks = self.tokenize(text)
        counts = self.ngram_counts(toks)
        # Build a single union bitset directly to reduce intermediate allocations
        C_union = Bitset.zeros(self.cfg.N)
        for sym, tf in counts.items():
            n = len(sym)
            fac = self._factory_for_order(n)
            a = self._alpha_for_order(n)
            r = 1 + int(a * np.log1p(tf))
            r = int(min(max(1, r), self.cfg.weight_Rmax))
            for rep in range(r):
                idxs = fac.indices(sym, replica=rep)
                C_union.set_indices(idxs)
        if C_union.popcount() == 0:
            return Bitset.zeros(self.cfg.N)
        # Pass as a single part to avoid stacking many arrays inside the bundler
        return self.bundler.bundle([C_union])

# ======================= Hamming/overlap utilities ====================== #

def overlaps_with_one(train_words: np.ndarray, query_words: np.ndarray) -> np.ndarray:
    n_train, W = train_words.shape
    acc = np.zeros(n_train, dtype=np.uint16)
    for w in range(W):
        acc += np_bit_count(train_words[:, w] & query_words[w])
    return acc


def knn_predict(train_words: np.ndarray, y_train: np.ndarray, test_words: np.ndarray, k: int = 1, weights: str = "uniform") -> np.ndarray:
    n_test = test_words.shape[0]
    preds = np.empty(n_test, dtype=np.int64)
    for i in range(n_test):
        ov = overlaps_with_one(train_words, test_words[i])
        if k == 1:
            preds[i] = y_train[int(np.argmax(ov))]
        else:
            idx = np.argpartition(ov, -k)[-k:]
            if weights == "distance":
                w = ov[idx].astype(np.float32) + 1e-6
                classes, inv = np.unique(y_train[idx], return_inverse=True)
                sums = np.bincount(inv, weights=w)
                preds[i] = classes[int(np.argmax(sums))]
            else:
                classes, inv = np.unique(y_train[idx], return_inverse=True)
                counts = np.bincount(inv)
                preds[i] = classes[int(np.argmax(counts))]
    return preds


def pairwise_hamming_block(X: np.ndarray, block: int = 256, k_target: int = 1024) -> np.ndarray:
    n, W = X.shape
    D = np.zeros((n, n), dtype=np.float32)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        Xi = X[i0:i1]
        O = np.zeros((i1 - i0, n), dtype=np.uint16)
        for w in range(W):
            A = Xi[:, [w]]
            B = X[:, w][None, :]
            O += np_bit_count(A & B)
        H = 2.0 * (k_target - O.astype(np.float32))
        D[i0:i1, :] = H
    return D

# =========================== Prototypes (class) ========================= #

def build_class_prototypes_per_seed(X_words: np.ndarray, y_train: np.ndarray, N_bits: int, k_target: int, seed: int, n_classes: int) -> np.ndarray:
    """Build one prototype per class for **one seed** by CPSE-bundling all its docs.
    Returns (n_classes, W) uint64 words. Uses the same (N_bits, k_target) as docs.
    """
    bundler = CPSEBundler(CPSEConfig(N=N_bits, k_target=k_target, seed=seed))
    W = N_bits // 64
    protos = np.empty((n_classes, W), dtype=np.uint64)
    for c in range(n_classes):
        idx = np.where(y_train == c)[0]
        if idx.size == 0:
            protos[c] = np.zeros(W, dtype=np.uint64)
            continue
        # Avoid copying each document row; bundling reads without mutation
        parts = [Bitset(N_bits, X_words[i]) for i in idx]
        Yc = bundler.bundle(parts)
        protos[c] = Yc.words
    return protos


def predict_with_prototypes(protos_words: np.ndarray, X_words: np.ndarray) -> np.ndarray:
    """Overlap to prototypes: protos_words (C,W), X_words (N,W) → preds (N,)"""
    C, W = protos_words.shape
    N = X_words.shape[0]
    preds = np.empty(N, dtype=np.int64)
    for i in range(N):
        acc = np.zeros(C, dtype=np.uint16)
        q = X_words[i]
        for w in range(W):
            acc += np_bit_count(protos_words[:, w] & q[w])
        preds[i] = int(np.argmax(acc))
    return preds

# ============================= 20NG driver ============================== #

# globals for multiprocessing
_RUNNER: Optional[TextCPSERunner] = None

def _init_worker(cfg_dict: dict):
    global _RUNNER
    _RUNNER = TextCPSERunner(TextCPSEConfig(**cfg_dict))

def _encode_one(doc: str) -> np.ndarray:
    bs = _RUNNER.encode_doc(doc)
    return bs.words


def _encode_one_idx(args: Tuple[int, str]) -> Tuple[int, np.ndarray]:
    i, doc = args
    bs = _RUNNER.encode_doc(doc)
    return i, bs.words


def encode_corpus(texts: Sequence[str], cfg: TextCPSEConfig, enc_workers: int) -> np.ndarray:
    W = cfg.N // 64
    if enc_workers == 1:
        runner = TextCPSERunner(cfg)
        X = np.empty((len(texts), W), dtype=np.uint64)
        for i, doc in enumerate(texts):
            bs = runner.encode_doc(doc)
            X[i] = bs.words
            if (i+1) % 500 == 0:
                print(f"  encoded {i+1}/{len(texts)}")
        return X
    else:
        with Pool(processes=enc_workers, initializer=_init_worker, initargs=(cfg.__dict__,)) as pool:
            X = np.empty((len(texts), W), dtype=np.uint64)
            # Stream results to preallocated array to reduce peak memory
            for i, words in pool.imap_unordered(_encode_one_idx, enumerate(texts), chunksize=128):
                X[i] = words
        return X

if __name__ == "__main__":
    # ---- Base Parameters (per-SEED) ----
    N_BITS     = 131_072         # larger code for quality
    K_ATOM     = 64
    K_TARGET   = 2_048
    # **Seed Ensemble**: set 1 or more seeds; codes will be concatenated
    SEEDS      = [123, 456]

    # per-order replica strength (IDF-free)
    WEIGHT_ALPHA_UNI = 1.2
    WEIGHT_ALPHA_BI  = 1.6
    WEIGHT_ALPHA_TRI = 1.8
    WEIGHT_RMAX      = 4

    # caching / parallel / subsets
    SDR_CACHE_SIZE   = 500_000
    ENC_WORKERS      = max(1, cpu_count() - 1)   # set to 1 to run single‑process
    TRAIN_EVAL_MAX   = 4000
    TEST_EVAL_MAX    = 2000
    UMAP_SUBSET      = 2000

    print("Loading 20 Newsgroups…")
    t0 = time.time()
    train = fetch_20newsgroups(subset="train", remove=("headers","footers","quotes"))
    test  = fetch_20newsgroups(subset="test",  remove=("headers","footers","quotes"))
    print(f"Train docs: {len(train.data)} | Test docs: {len(test.data)} | Classes: {len(train.target_names)}")

    # ---- Encode for each seed and concatenate ----
    n_classes = len(train.target_names)
    Xtr_list, Xte_list = [], []
    protos_list = []

    for sd in SEEDS:
        cfg = TextCPSEConfig(
            N=N_BITS, k_atom=K_ATOM, k_target=K_TARGET, seed=sd,
            use_bigrams=True, use_trigrams=True,
            weight_alpha_uni=WEIGHT_ALPHA_UNI, weight_alpha_bi=WEIGHT_ALPHA_BI,
            weight_alpha_tri=WEIGHT_ALPHA_TRI, weight_Rmax=WEIGHT_RMAX,
            sdr_cache_size=SDR_CACHE_SIZE,
        )
        print(f"Encoding train (seed={sd})…")
        Xtr_s = encode_corpus(train.data, cfg, ENC_WORKERS)
        print(f"Encoding test  (seed={sd})…")
        Xte_s = encode_corpus(test.data,  cfg, ENC_WORKERS)
        Xtr_list.append(Xtr_s)
        Xte_list.append(Xte_s)

        # Build per-seed class prototypes using same (N_BITS, K_TARGET)
        print(f"Building class prototypes (seed={sd})…")
        protos_s = build_class_prototypes_per_seed(Xtr_s, np.asarray(train.target), N_BITS, K_TARGET, sd, n_classes)
        protos_list.append(protos_s)

    # Concatenate features & prototypes across seeds
    Xtr = np.hstack(Xtr_list)
    Xte = np.hstack(Xte_list)
    protos = np.hstack(protos_list)

    print(f"Encoding+prototypes done in {time.time()-t0:.1f}s | train {Xtr.shape}, test {Xte.shape}, protos {protos.shape}")

    # ---- kNN evaluation on subsets ----
    tr_sel = np.arange(min(TRAIN_EVAL_MAX, Xtr.shape[0]))
    te_sel = np.arange(min(TEST_EVAL_MAX,  Xte.shape[0]))
    Xtr_s, ytr_s = Xtr[tr_sel], np.asarray(train.target)[tr_sel]
    Xte_s, yte_s = Xte[te_sel], np.asarray(test.target)[te_sel]

    print("kNN evaluation (overlap / Hamming, distance-weighted)…")
    best = (None, 0.0)
    for k in [1, 3, 5, 7, 9, 11, 13]:
        yhat = knn_predict(Xtr_s, ytr_s, Xte_s, k=k, weights="distance")
        acc = accuracy_score(yte_s, yhat)
        print(f"  k={k}: acc={acc:.4f}")
        if acc > best[1]:
            best = (k, acc)
    print(f"Best kNN: k={best[0]} acc={best[1]:.4f}")

    # ---- Prototype classifier (fast) ----
    print("Prototype classifier…")
    yhat_proto = predict_with_prototypes(protos, Xte_s)
    acc_proto = accuracy_score(yte_s, yhat_proto)
    print(f"  prototypes acc={acc_proto:.4f}")

    # ---- UMAP on a subset with precomputed Hamming ----
    n_umap = min(UMAP_SUBSET, Xtr.shape[0])
    print(f"UMAP on subset n={n_umap} (precomputed Hamming)…")
    idx = np.random.RandomState(42).choice(Xtr.shape[0], size=n_umap, replace=False)
    Xu = Xtr[idx]
    yu = np.asarray(train.target)[idx]

    # Effective target ones increase with the number of concatenated seeds
    K_TARGET_EFF = K_TARGET * len(SEEDS)
    D = pairwise_hamming_block(Xu, block=128, k_target=K_TARGET_EFF)

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="precomputed", random_state=42)
    emb = reducer.fit_transform(D)

    plt.figure(figsize=(8, 6))
    plt.scatter(emb[:,0], emb[:,1], s=6, c=yu)
    plt.title("20NG — CPSE sparse-binary (precomputed Hamming UMAP)")
    plt.xlabel("UMAP-1"); plt.ylabel("UMAP-2")
    plt.tight_layout()
    plt.show()
