from typing import Any, Dict, List, Optional, Tuple
import os
import time
import json
import numpy as np

try:
    from cpse import TextCPSERunner, TextCPSEConfig  # type: ignore
    try:
        from cpse import encode_corpus as cpse_encode_corpus  # type: ignore
    except Exception:
        cpse_encode_corpus = None  # type: ignore
except Exception:
    TextCPSERunner = None  # type: ignore
    TextCPSEConfig = None  # type: ignore
    cpse_encode_corpus = None  # type: ignore

from .utils import ensure_dir, write_json


try:
    np_bit_count = np.bit_count  # type: ignore[attr-defined]
except AttributeError:
    def np_bit_count(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.uint64, copy=False)
        y = x - ((x >> 1) & np.uint64(0x5555555555555555))
        y = (y & np.uint64(0x3333333333333333)) + ((y >> 2) & np.uint64(0x3333333333333333))
        y = (y + (y >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((y * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8, copy=False)


class RUTextCPSERunner:
    def __init__(self, cfg: Any):
        if TextCPSERunner is None or TextCPSEConfig is None:
            raise RuntimeError("cpse.py not available; ensure it's in PYTHONPATH")
        self.inner = TextCPSERunner(cfg)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        import re as _re
        token_re = _re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
        toks = token_re.findall(text.lower())
        return [t for t in toks if len(t) >= 3]

    def encode_doc(self, text: str):
        old_tok = self.inner.tokenize
        try:
            self.inner.tokenize = RUTextCPSERunner.tokenize  # type: ignore
            return self.inner.encode_doc(text)
        finally:
            self.inner.tokenize = old_tok  # type: ignore


class HDCInvertedIndex:
    def __init__(self, dimension: int):
        assert dimension % 64 == 0
        self.D = dimension
        self.W = dimension // 64
        self.doc_ids: List[str] = []
        self.doc_words: Optional[np.ndarray] = None
        self.postings: Dict[int, List[int]] = {}
        self.doc_texts: List[str] = []

    def add(self, doc_id: str, words: np.ndarray, text: Optional[str] = None) -> None:
        if self.doc_words is None:
            self.doc_words = words[None, :].copy()
        else:
            self.doc_words = np.vstack([self.doc_words, words])
        self.doc_ids.append(doc_id)
        self.doc_texts.append(text or "")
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
                self.postings.setdefault(bit_idx, []).append(len(self.doc_ids) - 1)
                x ^= lsb

    def retrieve(self, query_words: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        if self.doc_words is None:
            return []
        cands: List[int] = []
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
                if bit_idx in self.postings:
                    cands.extend(self.postings[bit_idx])
                x ^= lsb
        if not cands:
            return []
        cands = sorted(set(cands))
        q_pop = int(np_bit_count(query_words).sum())
        scores: List[Tuple[float, int]] = []
        for ci in cands:
            dw = self.doc_words[ci]
            inter = int(np_bit_count(dw & query_words).sum())
            if inter == 0:
                continue
            d_pop = int(np_bit_count(dw).sum())
            union = q_pop + d_pop - inter
            jac = inter / union if union > 0 else 0.0
            scores.append((jac, ci))
        scores.sort(reverse=True)
        return [(self.doc_ids[ci], float(s)) for s, ci in scores[:top_k]]

    def save(self, out_dir: str) -> None:
        ensure_dir(out_dir)
        write_json(os.path.join(out_dir, "doc_ids.json"), self.doc_ids)
        try:
            write_json(os.path.join(out_dir, "doc_meta.json"), [{"id": self.doc_ids[i], "text": self.doc_texts[i]} for i in range(len(self.doc_ids))])
        except Exception:
            pass
        assert self.doc_words is not None
        np.save(os.path.join(out_dir, "doc_words.npy"), self.doc_words)
        keys = np.fromiter(self.postings.keys(), dtype=np.int64)
        if keys.size == 0:
            np.save(os.path.join(out_dir, "post_keys.npy"), np.zeros(0, dtype=np.int64))
            np.save(os.path.join(out_dir, "post_offsets.npy"), np.zeros(1, dtype=np.int64))
            np.save(os.path.join(out_dir, "post_values.npy"), np.zeros(0, dtype=np.int32))
            return
        keys.sort()
        values_list: List[int] = []
        offsets = [0]
        for k in keys:
            lst = self.postings[int(k)]
            values_list.extend(lst)
            offsets.append(len(values_list))
        np.save(os.path.join(out_dir, "post_keys.npy"), keys)
        np.save(os.path.join(out_dir, "post_offsets.npy"), np.asarray(offsets, dtype=np.int64))
        np.save(os.path.join(out_dir, "post_values.npy"), np.asarray(values_list, dtype=np.int32))

    @staticmethod
    def load(in_dir: str) -> "HDCInvertedIndex":
        doc_ids = json.load(open(os.path.join(in_dir, "doc_ids.json"), "r", encoding="utf-8"))
        doc_words = np.load(os.path.join(in_dir, "doc_words.npy"))
        D = doc_words.shape[1] * 64
        idx = HDCInvertedIndex(D)
        idx.doc_ids = list(doc_ids)
        idx.doc_words = doc_words
        meta_path = os.path.join(in_dir, "doc_meta.json")
        if os.path.exists(meta_path):
            try:
                meta = json.load(open(meta_path, "r", encoding="utf-8"))
                idx.doc_texts = [m.get("text", "") for m in meta]
            except Exception:
                idx.doc_texts = [""] * len(idx.doc_ids)
        keys = np.load(os.path.join(in_dir, "post_keys.npy"))
        offsets = np.load(os.path.join(in_dir, "post_offsets.npy"))
        values = np.load(os.path.join(in_dir, "post_values.npy"))
        postings: Dict[int, List[int]] = {}
        for i, k in enumerate(keys):
            a, b = int(offsets[i]), int(offsets[i + 1])
            postings[int(k)] = values[a:b].tolist()
        idx.postings = postings
        return idx


def build_index(passages: List[Dict[str, Any]], out_index: str, params: Dict[str, Any], lang: str) -> None:
    if TextCPSERunner is None or TextCPSEConfig is None:
        raise RuntimeError("cpse.py not available; place it next to runner.py or install as module")
    D = int(params.get("dimension", 65536))
    sparsity = float(params.get("sparsity", 0.02))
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
    enc_workers = int(params.get("enc_workers", max(1, os.cpu_count() or 1)))

    cfg_cpse = TextCPSEConfig(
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

    runner = RUTextCPSERunner(cfg_cpse) if str(lang).lower().startswith("ru") else TextCPSERunner(cfg_cpse)
    encode = runner.encode_doc
    idx = HDCInvertedIndex(D)
    t0 = time.time()
    texts = [p.get("text", "") for p in passages]
    if cpse_encode_corpus is not None and enc_workers >= 1:
        print(f"Encoding corpus with CPSE multiprocess (workers={enc_workers})…")
        X_words = cpse_encode_corpus(texts, TextCPSEConfig(
            N=D, k_atom=k_atom, k_target=k_target, seed=seed,
            use_bigrams=use_bi, use_trigrams=use_tri,
            weight_alpha_uni=w_uni, weight_alpha_bi=w_bi, weight_alpha_tri=w_tri,
            weight_Rmax=w_rmax, sdr_cache_size=cache_size,
        ), enc_workers)
        for i, p in enumerate(passages):
            idx.add(p["passage_id"], X_words[i], text=p.get("text"))
            if (i + 1) % 2000 == 0:
                print(f"  added {i+1}/{len(passages)}")
    else:
        for i, p in enumerate(passages):
            bs = encode(p["text"])  # Bitset
            words = bs.words  # uint64 array
            idx.add(p["passage_id"], words, text=p.get("text"))
            if (i + 1) % 1000 == 0:
                print(f"  encoded {i+1}/{len(passages)}")
    idx.save(out_index)
    write_json(os.path.join(out_index, "meta.json"), {"method": "hdc", "lang": lang, "num_docs": len(passages), "build_s": time.time()-t0, "N": D, "k_target": k_target})
    print(f"HDC index saved to {out_index}")


def retrieve(out_index: str, queries: List[Tuple[str, str]], top_k: int, params: Dict[str, Any]) -> List[List[Tuple[str, float]]]:
    if TextCPSERunner is None or TextCPSEConfig is None:
        raise RuntimeError("cpse.py not available; place it next to runner.py or install as module")
    idx = HDCInvertedIndex.load(out_index)
    D = int(params.get("dimension", idx.D))
    sparsity = float(params.get("sparsity", 0.02))
    k_target = max(1, int(D * sparsity))
    cfg_cpse = TextCPSEConfig(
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
    # Use EN by default; caller can set RU at higher level if needed
    runner = TextCPSERunner(cfg_cpse)
    results: List[List[Tuple[str, float]]] = []
    for _qid, qtext in queries:
        bs = runner.encode_doc(qtext)
        hits = idx.retrieve(bs.words, top_k=top_k)
        results.append(hits)
    return results


