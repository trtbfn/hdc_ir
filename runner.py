import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
try:
    np_bit_count = np.bit_count  # type: ignore[attr-defined]
except AttributeError:  # fallback for older NumPy
    def np_bit_count(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.uint64, copy=False)
        y = x - ((x >> 1) & np.uint64(0x5555555555555555))
        y = (y & np.uint64(0x3333333333333333)) + ((y >> 2) & np.uint64(0x3333333333333333))
        y = (y + (y >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((y * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8, copy=False)

try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # type: ignore

try:
    from datasets import load_dataset  # type: ignore
except Exception:
    load_dataset = None  # type: ignore

try:
    import ir_datasets  # type: ignore
except Exception:
    ir_datasets = None  # type: ignore

try:
    import bm25s  # type: ignore
except Exception:
    bm25s = None  # type: ignore

# Optional modular imports (split into submodules)
try:
    from modules.datasets import (
        build_passages_from_dataset as ds_build_passages,
        save_pyserini_json_collection as ds_save_pyserini_json_collection,
        derive_queries as ds_derive_queries,
    )
except Exception:
    ds_build_passages = None  # type: ignore
    ds_save_pyserini_json_collection = None  # type: ignore
    ds_derive_queries = None  # type: ignore

try:
    from modules.pyserini_mod import build_index as pyserini_build_index, search as pyserini_search_mod
except Exception:
    pyserini_build_index = None  # type: ignore
    pyserini_search_mod = None  # type: ignore

try:
    from modules.bm25s_mod import build_index as bm25s_build_index, retrieve as bm25s_retrieve_mod
except Exception:
    bm25s_build_index = None  # type: ignore
    bm25s_retrieve_mod = None  # type: ignore

try:
    from modules.hdc_mod import build_index as hdc_build_index_mod, retrieve as hdc_retrieve_mod
except Exception:
    hdc_build_index_mod = None  # type: ignore
    hdc_retrieve_mod = None  # type: ignore

try:
    from modules.splade_mod import build_index as splade_build_index_mod, retrieve as splade_retrieve_mod
except Exception:
    splade_build_index_mod = None  # type: ignore
    splade_retrieve_mod = None  # type: ignore

# Optional fast hashing for feature hashing
try:
    import mmh3  # type: ignore
except Exception:
    mmh3 = None  # type: ignore

try:
    import torch  # type: ignore
    from transformers import AutoTokenizer, AutoModelForMaskedLM  # type: ignore
except Exception:
    torch = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModelForMaskedLM = None  # type: ignore


# ------------------------------ Utilities ------------------------------ #

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def read_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("pyyaml is required: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_text(s: str) -> str:
    return " ".join(s.replace("\n", " ").split())


def sliding_windows(tokens: List[str], window: int, stride: int) -> Iterable[Tuple[int, List[str]]]:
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


# -------------------------- JSONL dataset loader ------------------------- #

def _open_maybe_remote(path_or_url: str):
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        import urllib.request as _url
        return _url.urlopen(path_or_url)
    return open(path_or_url, "rb")


def load_jsonl_records(path_or_url: str) -> List[Dict[str, Any]]:
    print(f"Loading JSONL: {path_or_url}")
    recs: List[Dict[str, Any]] = []
    with _open_maybe_remote(path_or_url) as fh:
        for raw in fh:
            try:
                line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
            except Exception:
                line = raw
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    print(f"Loaded records: {len(recs)}")
    return recs


def try_load_first_jsonl(urls: List[str]) -> List[Dict[str, Any]]:
    last_err = None
    for u in urls:
        try:
            return load_jsonl_records(u)
        except Exception as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    return []


def load_scifact_qrels_from_zip() -> Dict[str, set]:
    url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    print("Downloading qrels from:", url)
    import urllib.request as _url
    with _url.urlopen(url) as resp:
        data = resp.read()
    qrels_map: Dict[str, set] = {}
    with ZipFile(BytesIO(data)) as zf:
        # find any qrels *.tsv inside zip
        candidates = [n for n in zf.namelist() if "/qrels/" in n and n.endswith(".tsv")]
        if not candidates:
            print("No qrels TSV found in zip")
            return qrels_map
        # prefer test.tsv if present
        path = None
        for n in candidates:
            if n.endswith("/test.tsv"):
                path = n
                break
        if path is None:
            path = candidates[0]
        print("Parsing qrels:", path)
        with zf.open(path) as fh:
            for raw in fh:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line.lower().startswith("#") or line.lower().startswith("qid"):
                    continue
                parts = line.split()
                # Accept 3-col or 4-col
                if len(parts) == 3:
                    qid, did, rel = parts
                elif len(parts) >= 4:
                    qid, _q0, did, rel = parts[0], parts[1], parts[2], parts[3]
                else:
                    continue
                try:
                    rel_val = int(rel)
                except Exception:
                    # some files may have float/str; treat non-zero as relevant
                    try:
                        rel_val = int(float(rel))
                    except Exception:
                        rel_val = 0
                if rel_val <= 0:
                    continue
                qrels_map.setdefault(str(qid), set()).add(str(did))
    print("Loaded qrels entries:", sum(len(v) for v in qrels_map.values()))
    return qrels_map


# ------------------------- Passage Preprocessing ------------------------ #

def build_passages_from_dataset(
    hf_id: str,
    split: str,
    name: Optional[str],
    id_field: str,
    title_field: Optional[str],
    text_field: str,
    url_field: Optional[str],
    passage_len: int,
    stride: int,
    max_docs: Optional[int] = None,
    filter_field: Optional[str] = None,
    filter_equals: Optional[str] = None,
    random_sample: bool = False,
    shuffle_seed: int = 42,
) -> List[Dict[str, Any]]:
    ds = None
    # Fallback: custom loaders for a few known datasets to avoid script execution
    if hf_id == "allenai/scifact":
        # Try multiple known paths for SciFact JSONL; if all fail, fallback to ir_datasets (BEIR SciFact)
        try:
            if split == "corpus":
                ds = try_load_first_jsonl([
                    "https://raw.githubusercontent.com/allenai/scifact/master/data/corpus.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/main/data/corpus.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/master/data/release/corpus.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/main/data/release/corpus.jsonl",
                ])
            elif split == "claims":
                ds = try_load_first_jsonl([
                    "https://raw.githubusercontent.com/allenai/scifact/master/data/claims.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/main/data/claims.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/master/data/release/claims.jsonl",
                    "https://raw.githubusercontent.com/allenai/scifact/main/data/release/claims.jsonl",
                ])
            else:
                ds = []
        except Exception:
            # dynamic import to reflect newly installed packages during same session
            try:
                irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
            except Exception:
                raise RuntimeError("Failed to fetch SciFact JSONL remotely and ir_datasets not installed. pip install ir_datasets")
            print("Falling back to ir_datasets: beir/scifact")
            irds = irds_pkg.load("beir/scifact")
            if split == "corpus":
                # Convert docs iterator to list of dicts matching downstream expectations
                docs = []
                for d in irds.docs_iter():
                    docs.append({"_id": d.doc_id, "title": d.title or "", "text": d.text or ""})
                ds = docs
            elif split == "claims":
                qs = []
                for q in irds.queries_iter():
                    qs.append({"_id": q.query_id, "text": q.text})
                ds = qs
            else:
                ds = []
    elif isinstance(hf_id, str) and hf_id.startswith("beir/"):
        # Generic BEIR dataset support via ir_datasets
        try:
            irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
        except Exception:
            raise RuntimeError("ir_datasets is required for BEIR datasets: pip install ir_datasets")
        print(f"Loading BEIR via ir_datasets: {hf_id} split={split}")
        try:
            irds = irds_pkg.load(hf_id)
        except Exception:
            # Some datasets require explicit split suffix; for corpus we still use docs_iter on base
            irds = irds_pkg.load(hf_id)
        if str(split).lower() == "corpus":
            docs = []
            for d in irds.docs_iter():
                docs.append({"_id": d.doc_id, "title": getattr(d, "title", "") or "", "text": getattr(d, "text", "") or ""})
            ds = docs
        else:
            ds = []
    else:
        if load_dataset is None:
            raise RuntimeError("datasets is required: pip install datasets")
        print(f"Loading corpus dataset: id={hf_id} name={name} split={split}")
        ds = load_dataset(hf_id, name=name, split=split) if name else load_dataset(hf_id, split=split)
        if random_sample and hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=shuffle_seed)
        try:
            n = len(ds)
        except Exception:
            n = -1
        print(f"Loaded corpus records: {n}")
    passages: List[Dict[str, Any]] = []
    docs_added = 0
    for ex_idx, ex in enumerate(ds):
        if filter_field is not None:
            if str(ex.get(filter_field)) != str(filter_equals):
                continue
        # Document id with robust fallbacks
        did_val = ex.get(id_field) if id_field in ex else None
        if did_val is None or str(did_val) in ("", "None"):
            did_val = ex.get("docid") or ex.get("_id") or ex.get("id") or ex_idx
        did = str(did_val)
        # Title with fallbacks
        title_val = None
        if title_field and title_field in ex:
            title_val = ex.get(title_field)
        if title_val is None:
            title_val = ex.get("title") or ex.get("doc_title")
        title = str(title_val or "")
        # URL with fallbacks
        url_val = None
        if url_field and url_field in ex:
            url_val = ex.get(url_field)
        if url_val is None:
            url_val = ex.get("url") or ex.get("source") or ex.get("doi")
        url = str(url_val or "")
        # Text with fallbacks
        txt = ex.get(text_field) or ex.get("text") or ex.get("abstract") or ex.get("contents") or ex.get("document")
        if txt is None or str(txt).strip() == "":
            # Skip if text field missing
            continue
        text_norm = normalize_text(str(txt))
        toks = text_norm.split()
        no_split = False
        try:
            no_split = bool(os.environ.get("NO_SPLIT_PASSAGES", "0") == "1")
        except Exception:
            no_split = False
        if no_split or passage_len <= 0:
            passages.append({
                "doc_id": did,
                "passage_id": did,
                "title": title,
                "url": url,
                "text": text_norm,
            })
        else:
            for start, tok_slice in sliding_windows(toks, passage_len, stride):
                ptxt = " ".join(tok_slice)
                passages.append({
                    "doc_id": did,
                    "passage_id": f"{did}:{start}",
                    "title": title,
                    "url": url,
                    "text": ptxt,
                })
        docs_added += 1
        if max_docs is not None and docs_added >= int(max_docs):
            break
    return passages


def save_pyserini_json_collection(passages: List[Dict[str, Any]], out_dir: str) -> str:
    # Pyserini expects JSON files with fields: id, contents, raw (optional)
    coll_dir = Path(out_dir) / "collection"
    ensure_dir(str(coll_dir))
    shard_path = coll_dir / "docs.jsonl"
    with open(shard_path, "w", encoding="utf-8") as f:
        for p in passages:
            pid = p["passage_id"]
            title = p.get("title", "")
            text = p["text"]
            contents = (title + "\n" + text).strip()
            f.write(json.dumps({"id": pid, "contents": contents}, ensure_ascii=False) + "\n")
    return str(coll_dir)


"""
HDC encoding via CPSE pipeline from cpse.py
- Uses TextCPSERunner to encode text into fixed-sparsity sparse-binary hypervectors.
"""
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


class RUTextCPSERunner:
    """RU-friendly wrapper around TextCPSERunner with Cyrillic-aware tokenization."""
    def __init__(self, cfg: Any):
        if TextCPSERunner is None or TextCPSEConfig is None:
            raise RuntimeError("cpse.py not available; ensure it's in PYTHONPATH")
        self.inner = TextCPSERunner(cfg)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        # Allow Cyrillic + Latin + digits + underscore; keep length>=3; no EN stopword filtering
        import re as _re
        TOKEN_RE_RU = _re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")
        toks = TOKEN_RE_RU.findall(text.lower())
        return [t for t in toks if len(t) >= 3]

    def encode_doc(self, text: str):
        # Monkey-patch tokenize for RU on the fly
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
        self.doc_words: Optional[np.ndarray] = None  # (N, W) uint64
        # postings as mapping from bit index -> list of doc indices
        self.postings: Dict[int, List[int]] = {}
        self.doc_texts: List[str] = []

    def add(self, doc_id: str, words: np.ndarray, text: Optional[str] = None) -> None:
        if self.doc_words is None:
            self.doc_words = words[None, :].copy()
        else:
            self.doc_words = np.vstack([self.doc_words, words])
        self.doc_ids.append(doc_id)
        self.doc_texts.append(text or "")
        # fill postings
        # iterate set bits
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

    def _overlap(self, a_words: np.ndarray, b_words: np.ndarray) -> int:
        # Count bits in intersection
        return int(np_bit_count(a_words & b_words).sum())

    def retrieve(self, query_words: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        if self.doc_words is None:
            return []
        # candidate docs from union of postings
        cands: List[int] = []
        W = self.W
        for w in range(W):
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
        # Precompute popcounts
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
        out: List[Tuple[str, float]] = []
        for s, ci in scores[:top_k]:
            out.append((self.doc_ids[ci], float(s)))
        return out

    def save(self, out_dir: str) -> None:
        ensure_dir(out_dir)
        # Save doc ids
        write_json(os.path.join(out_dir, "doc_ids.json"), self.doc_ids)
        # Save doc texts for analysis
        try:
            write_json(os.path.join(out_dir, "doc_meta.json"), [{"id": self.doc_ids[i], "text": self.doc_texts[i]} for i in range(len(self.doc_ids))])
        except Exception:
            pass
        # Save words
        assert self.doc_words is not None
        np.save(os.path.join(out_dir, "doc_words.npy"), self.doc_words)
        # Save postings compactly
        # Flatten postings to (keys, offsets, values)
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
        # Load texts if present
        meta_path = os.path.join(in_dir, "doc_meta.json")
        if os.path.exists(meta_path):
            try:
                meta = json.load(open(meta_path, "r", encoding="utf-8"))
                txts = [m.get("text", "") for m in meta]
                idx.doc_texts = txts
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


# ------------------------------ BM25 (Pyserini) ------------------------------ #

def pyserini_index(collection_dir: str, index_dir: str, analyzer: Optional[str], threads: int = 8) -> None:
    # Prefer running the CLI entrypoint to avoid API drift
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
    if analyzer:
        cmd += ["--analyze","--language", analyzer]
    print("[pyserini] indexing:", " ".join(cmd))
    os.makedirs(index_dir, exist_ok=True)
    start = time.time()
    rc = os.system(" ".join(cmd))
    if rc != 0:
        raise RuntimeError("pyserini indexing failed. Ensure Java and pyserini are installed.")
    print(f"[pyserini] index built in {time.time() - start:.1f}s at {index_dir}")


def pyserini_search(index_dir: str, queries: List[Tuple[str, str]], top_k: int, retriever_cfg: Optional[Dict[str, Any]] = None) -> List[List[Tuple[str, float]]]:
    try:
        from pyserini.search import SimpleSearcher  # type: ignore
    except Exception as e:
        raise RuntimeError("pyserini is required for BM25 search: pip install pyserini") from e
    searcher = SimpleSearcher(index_dir)
    # Optional RM3 pseudo-relevance feedback
    try:
        rm3_cfg = (retriever_cfg or {}).get("params", {}).get("rm3", {})
        if bool(rm3_cfg.get("use", False)):
            fb_terms = int(rm3_cfg.get("fb_terms", 20))
            fb_docs = int(rm3_cfg.get("fb_docs", 10))
            orig_w  = float(rm3_cfg.get("original_query_weight", 0.5))
            try:
                searcher.set_rm3(fb_terms=fb_terms, fb_docs=fb_docs, original_query_weight=orig_w)
                print(f"[pyserini] RM3 enabled: fb_terms={fb_terms} fb_docs={fb_docs} oqw={orig_w}")
            except Exception:
                # Older pyserini versions may not support kwargs; try positional
                try:
                    searcher.set_rm3(fb_terms, fb_docs, orig_w)
                    print(f"[pyserini] RM3 enabled (positional): fb_terms={fb_terms} fb_docs={fb_docs} oqw={orig_w}")
                except Exception:
                    print("[pyserini] RM3 requested but not supported by current pyserini version; continuing without RM3")
    except Exception:
        pass
    results: List[List[Tuple[str, float]]] = []
    for qid, qtext in queries:
        hits = searcher.search(qtext, k=top_k)
        results.append([(h.docid, float(h.score)) for h in hits])
    return results


# ------------------------------- Runner cmds ------------------------------- #

def cmd_build_index(cfg: Dict[str, Any]) -> None:
    lang = cfg.get("experiment", {}).get("lang", "en")
    method = cfg.get("index", {}).get("method")
    out_index = cfg.get("index", {}).get("output_index_path")
    ds_cfg = cfg.get("dataset", {})
    # allow specifying a separate corpus dataset under dataset.corpus
    ds_corpus = ds_cfg.get("corpus", ds_cfg)
    pre = ds_corpus.get("preprocess", ds_cfg.get("preprocess", {}))
    print("Using corpus fields:", {
        "id": ds_corpus.get("id"),
        "name": ds_corpus.get("name"),
        "split": ds_corpus.get("split", ds_cfg.get("split")),
        "id_field": ds_corpus.get("id_field", ds_cfg.get("id_field")),
        "title_field": ds_corpus.get("title_field", ds_cfg.get("title_field")),
        "text_field": ds_corpus.get("text_field", ds_cfg.get("text_field")),
    })
    passages = (ds_build_passages or build_passages_from_dataset)(
        hf_id=ds_corpus.get("id"),
        split=ds_corpus.get("split", ds_cfg.get("split", "validation")),
        name=ds_corpus.get("name"),
        id_field=ds_corpus.get("id_field", ds_cfg.get("id_field", "id")),
        title_field=ds_corpus.get("title_field", ds_cfg.get("title_field")),
        text_field=ds_corpus.get("text_field", ds_cfg.get("text_field", "text")),
        url_field=ds_corpus.get("url_field", ds_cfg.get("url_field")),
        passage_len=int(pre.get("passage_len", 300)),
        stride=int(pre.get("stride", 100)),
        max_docs=pre.get("max_docs"),
        filter_field=(pre.get("filter") or {}).get("field"),
        filter_equals=(pre.get("filter") or {}).get("equals"),
        random_sample=bool(pre.get("random_sample", False)),
        shuffle_seed=int(pre.get("shuffle_seed", 42)),
    )
    print(f"Passages built: {len(passages)}")
    if len(passages) == 0:
        raise RuntimeError(
            "No passages built. The specified dataset likely lacks a document text field (e.g., NQ-Open is queries-only). "
            "Provide a separate corpus under dataset.corpus with id/title/text fields."
        )
    ensure_dir(out_index)

    if method == "bm25":
        coll_dir = (ds_save_pyserini_json_collection or save_pyserini_json_collection)(passages, out_index)
        analyzer = cfg.get("index", {}).get("params", {}).get("analyzer")
        if pyserini_build_index is not None:
            pyserini_build_index(coll_dir, out_index, analyzer=analyzer, threads=8)
        else:
            pyserini_index(coll_dir, out_index, analyzer=analyzer, threads=8)
        # Save meta
        write_json(os.path.join(out_index, "meta.json"), {"method": "bm25", "lang": lang, "num_docs": len(passages)})
        return

    if method == "bm25s":
        if bm25s_build_index is not None:
            bm25s_build_index(passages, out_index, cfg, lang)
            return
        if bm25s is None:
            raise RuntimeError("bm25s is required: pip install bm25s[full]")
        doc_ids: List[str] = []
        texts: List[str] = []
        for p in passages:
            doc_ids.append(p["passage_id"])
            title = p.get("title", "")
            txt = p.get("text", "")
            texts.append(((title + "\n" + txt).strip()))
        print(f"Tokenizing {len(texts)} documents for BM25S…")
        corpus_tokens = bm25s.tokenize(texts)
        params = cfg.get("index", {}).get("params", {})
        bm25_method = params.get("method", "lucene")
        t0 = time.time()
        # Support both legacy/newer APIs
        if hasattr(bm25s.BM25, "fit"):
            retr = bm25s.BM25(method=bm25_method).fit(corpus_tokens)
        else:
            retr = bm25s.BM25(corpus=texts, method=bm25_method)
            retr.index(corpus_tokens)
        ensure_dir(out_index)
        retr.save(out_index)
        write_json(os.path.join(out_index, "doc_ids.json"), doc_ids)
        # Save doc tokens for PRF (pseudo-relevance feedback)
        try:
            tok_path = os.path.join(out_index, "doc_tokens.jsonl")
            with open(tok_path, "w", encoding="utf-8") as f:
                for did, toks in zip(doc_ids, corpus_tokens):
                    f.write(json.dumps({"id": did, "tokens": toks}, ensure_ascii=False) + "\n")
        except Exception:
            pass
        write_json(os.path.join(out_index, "meta.json"), {"method": "bm25s", "lang": lang, "num_docs": len(texts), "build_s": time.time()-t0, "variant": bm25_method})
        print(f"BM25S index saved to {out_index}")
        return

    if method == "hdc":
        if hdc_build_index_mod is not None:
            params = cfg.get("index", {}).get("params", {})
            hdc_build_index_mod(passages, out_index, params, lang)
            return
        if TextCPSERunner is None or TextCPSEConfig is None:
            raise RuntimeError("cpse.py not available; place it next to runner.py or install as module")
        params = cfg.get("index", {}).get("params", {})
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
        if lang.lower().startswith("ru"):
            runner = RUTextCPSERunner(cfg_cpse)
            encode = runner.encode_doc
        else:
            runner = TextCPSERunner(cfg_cpse)
            encode = runner.encode_doc

        idx = HDCInvertedIndex(D)
        t0 = time.time()
        # Parallel encode using cpse.encode_corpus if available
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
        return

    if method == "splade":
        if splade_build_index_mod is not None:
            params = cfg.get("index", {}).get("params", {})
            splade_build_index_mod(passages, out_index, params, lang)
            return
        if AutoTokenizer is None or AutoModelForMaskedLM is None:
            raise RuntimeError("transformers and torch are required for SPLADE: pip install transformers torch --upgrade")
        params = cfg.get("index", {}).get("params", {})
        model_name = params.get("doc_encoder", params.get("encoder", "naver/splade_v2_distil"))
        device_pref = str(params.get("device", "auto"))
        batch_size = int(params.get("batch_size", 16))
        max_len = int(params.get("max_doc_length", 512))
        keep_top_terms = int(params.get("keep_top_terms", 128))

        print(f"Loading SPLADE encoder: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForMaskedLM.from_pretrained(model_name)
        if device_pref == "auto":
            device = "cuda" if hasattr(torch, "cuda") and torch.cuda.is_available() else "cpu"
        else:
            device = device_pref
        model.to(device)
        model.eval()

        # Build corpus texts
        doc_ids: List[str] = []
        texts: List[str] = []
        for p in passages:
            doc_ids.append(p["passage_id"])
            title = p.get("title", "")
            txt = p.get("text", "")
            texts.append(((title + "\n" + txt).strip()))

        def encode_batch(texts_batch: List[str]) -> List[Dict[int, float]]:
            with torch.no_grad():
                toks = tokenizer(texts_batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                toks = {k: v.to(device) for k, v in toks.items()}
                logits = model(**toks).logits  # (B, L, V)
                act = torch.log1p(torch.relu(logits))  # (B, L, V)
                weights, _ = torch.max(act, dim=1)  # (B, V)
                weights = weights.cpu()
                out: List[Dict[int, float]] = []
                for i in range(weights.size(0)):
                    w = weights[i]
                    if keep_top_terms > 0 and keep_top_terms < w.numel():
                        topw, topi = torch.topk(w, k=keep_top_terms)
                        vec = {int(topi[j]): float(topw[j]) for j in range(topi.size(0)) if float(topw[j]) > 0.0}
                    else:
                        nz = torch.nonzero(w > 0.0, as_tuple=False).flatten()
                        vec = {int(idx): float(w[idx]) for idx in nz.tolist()}
                    out.append(vec)
                return out

        # postings: term_id -> (doc_idx, score)
        postings: Dict[int, List[Tuple[int, float]]] = {}
        t0 = time.time()
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            vecs = encode_batch(batch)
            for j, vec in enumerate(vecs):
                di = i + j
                for tid, wt in vec.items():
                    postings.setdefault(int(tid), []).append((int(di), float(wt)))
            if (i // batch_size) % 10 == 0:
                print(f"  encoded {min(i+batch_size, len(texts))}/{len(texts)}")

        ensure_dir(out_index)
        # Save postings compactly
        keys = np.fromiter(postings.keys(), dtype=np.int64)
        keys.sort()
        values_docs: List[int] = []
        values_scores: List[float] = []
        offsets = [0]
        for k in keys:
            lst = postings[int(k)]
            for (di, wt) in lst:
                values_docs.append(int(di))
                values_scores.append(float(wt))
            offsets.append(len(values_docs))
        np.save(os.path.join(out_index, "post_keys.npy"), keys)
        np.save(os.path.join(out_index, "post_offsets.npy"), np.asarray(offsets, dtype=np.int64))
        np.save(os.path.join(out_index, "post_docids.npy"), np.asarray(values_docs, dtype=np.int32))
        np.save(os.path.join(out_index, "post_scores.npy"), np.asarray(values_scores, dtype=np.float32))
        write_json(os.path.join(out_index, "doc_ids.json"), doc_ids)
        write_json(os.path.join(out_index, "meta.json"), {"method": "splade", "lang": lang, "num_docs": len(texts), "build_s": time.time()-t0, "model": model_name, "keep_top_terms": keep_top_terms})
        print(f"SPLADE index saved to {out_index}")
        return

    raise ValueError(f"Unsupported method: {method}")


def derive_queries(cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
    lang = cfg.get("experiment", {}).get("lang", "en")
    ds_cfg = cfg.get("dataset", {})
    ds_queries = ds_cfg.get("queries", ds_cfg)
    hf_id = ds_queries.get("id")
    name = ds_queries.get("name")
    split = ds_queries.get("split", ds_cfg.get("split", "validation"))
    # BEIR generic query loader (prefer /test queries)
    try:
        cfg_ids = [
            str(ds_cfg.get("id") or ""),
            str((ds_cfg.get("corpus", {}) or {}).get("id") if isinstance(ds_cfg.get("corpus"), dict) else ""),
            str(ds_queries.get("id") or ""),
        ]
        beir_id = next((s for s in cfg_ids if s.startswith("beir/")), None)
        if beir_id:
            from importlib import import_module as _imp
            irds_pkg = ir_datasets if ir_datasets is not None else _imp("ir_datasets")
            # Try /test, then base
            irds = None
            try:
                irds = irds_pkg.load(beir_id + "/test")
            except Exception:
                irds = irds_pkg.load(beir_id)
            return [(str(q.query_id), str(q.text)) for q in irds.queries_iter()]
    except Exception:
        pass
    # Heuristic: for NQ-Open, use 'question' field if present
    if load_dataset is None:
        raise RuntimeError("datasets is required: pip install datasets")
    queries: List[Tuple[str, str]] = []
    # Special-case SciFact to avoid scripts and ensure qrels alignment
    if (hf_id == "allenai/scifact" and split == "claims") or (hf_id == "beir/scifact" and split == "queries"):
        urls = [
            "https://raw.githubusercontent.com/allenai/scifact/master/data/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/main/data/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/master/data/release/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/main/data/release/claims.jsonl",
        ]
        recs = []
        try:
            # For allenai/scifact, try raw; for beir/scifact use ir_datasets test split to match qrels
            if hf_id == "allenai/scifact":
                recs = try_load_first_jsonl(urls)
            else:
                irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
                irds = irds_pkg.load("beir/scifact/test")
                recs = [{"_id": q.query_id, "text": q.text} for q in irds.queries_iter()]
        except Exception:
            # dynamic import fallback / raw fallback
            try:
                irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
                irds = irds_pkg.load("beir/scifact/test")
                recs = [{"_id": q.query_id, "text": q.text} for q in irds.queries_iter()]
            except Exception:
                if hf_id == "allenai/scifact":
                    recs = try_load_first_jsonl(urls)
                else:
                    recs = []
        q_id_field = ds_queries.get("id_field") or ("_id" if hf_id == "beir/scifact" else "id")
        q_text_field = ds_queries.get("text_field") or ("text" if hf_id == "beir/scifact" else "claim")
        for ex in recs:
            q = ex.get(q_text_field)
            qid = str(ex.get(q_id_field, len(queries)))
            if q is not None:
                queries.append((qid, str(q)))
        return queries
    # Generic path
    if load_dataset is None:
        return []
    try:
        ds = load_dataset(hf_id, name=name, split=split)
    except Exception:
        return []
    q_id_field = ds_queries.get("id_field") or "id"
    q_text_field = ds_queries.get("text_field") or "question"
    for ex in ds:
        q = ex.get(q_text_field) or ex.get("query")
        qid = str(ex.get(q_id_field, len(queries)))
        if q is not None:
            queries.append((qid, str(q)))
    return queries


def cmd_retrieve(cfg: Dict[str, Any]) -> None:
    method = cfg.get("index", {}).get("method")
    out_index = cfg.get("index", {}).get("output_index_path")
    top_k = int(cfg.get("retriever", {}).get("top_k", 10))
    # Queries: try to derive; else expect queries.jsonl with {id, text}
    queries = (ds_derive_queries or derive_queries)(cfg)
    if not queries:
        qpath = Path(cfg.get("output", {}).get("run_dir", ".")) / "queries.jsonl"
        if qpath.exists():
            with open(qpath, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    qid = str(obj.get("id"))
                    qtext = obj.get("text")
                    if qtext:
                        queries.append((qid, str(qtext)))
    if not queries:
        raise RuntimeError("No queries found. Provide queries.jsonl or use a dataset with question/query field.")

    results: List[List[Tuple[str, float]]] = []
    latencies_ms: List[float] = []
    t_all = time.time()
    if method == "bm25":
        t0 = time.time()
        if pyserini_search_mod is not None:
            results = pyserini_search_mod(out_index, queries, top_k=top_k, retriever_cfg=cfg.get("retriever", {}))
        else:
            results = pyserini_search(out_index, queries, top_k=top_k, retriever_cfg=cfg.get("retriever", {}))
        t1 = time.time()
        per = (t1 - t0) / max(1, len(queries))
        latencies_ms = [per * 1000.0] * len(queries)
    elif method == "bm25s":
        t0 = time.time()
        if bm25s_retrieve_mod is not None:
            results = bm25s_retrieve_mod(out_index, queries, top_k, cfg)
        else:
            from modules import bm25s_mod as _bm25s
            results = _bm25s.retrieve(out_index, queries, top_k, cfg)
        t1 = time.time()
        per = (t1 - t0) / max(1, len(queries))
        latencies_ms = [per * 1000.0] * len(queries)
    elif method == "hdc":
        params = cfg.get("index", {}).get("params", {})
        t0 = time.time()
        if hdc_retrieve_mod is not None:
            results = hdc_retrieve_mod(out_index, queries, top_k, params)
            t1 = time.time()
            per = (t1 - t0) / max(1, len(queries))
            latencies_ms = [per * 1000.0] * len(queries)
        else:
            if TextCPSERunner is None or TextCPSEConfig is None:
                raise RuntimeError("cpse.py not available; place it next to runner.py or install as module")
            idx = HDCInvertedIndex.load(out_index)
            D = int(params.get("dimension", 65536))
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
            lang = cfg.get("experiment", {}).get("lang", "en")
            if lang.lower().startswith("ru"):
                runner = RUTextCPSERunner(cfg_cpse)
                encode = runner.encode_doc
            else:
                runner = TextCPSERunner(cfg_cpse)
                encode = runner.encode_doc
            for _qid, qtext in queries:
                t_q = time.time()
                bs = encode(qtext)
                q_words = bs.words
                hits = idx.retrieve(q_words, top_k=top_k)
                latencies_ms.append((time.time() - t_q) * 1000.0)
                results.append(hits)
    elif method == "splade":
        t0 = time.time()
        if splade_retrieve_mod is not None:
            results = splade_retrieve_mod(out_index, queries, top_k, cfg)
            t1 = time.time()
            per = (t1 - t0) / max(1, len(queries))
            latencies_ms = [per * 1000.0] * len(queries)
        else:
            # Keep fallback in-file implementation
            if AutoTokenizer is None or AutoModelForMaskedLM is None:
                raise RuntimeError("transformers and torch are required for SPLADE: pip install transformers torch --upgrade")
            idx_dir = out_index
            keys = np.load(os.path.join(idx_dir, "post_keys.npy"))
            offsets = np.load(os.path.join(idx_dir, "post_offsets.npy"))
            values_docs = np.load(os.path.join(idx_dir, "post_docids.npy"))
            values_scores = np.load(os.path.join(idx_dir, "post_scores.npy"))
            doc_ids = json.load(open(os.path.join(idx_dir, "doc_ids.json"), "r", encoding="utf-8"))
            term_to_slice: Dict[int, Tuple[int, int]] = {}
            for i, k in enumerate(keys):
                a, b = int(offsets[i]), int(offsets[i+1])
                term_to_slice[int(k)] = (a, b)
            params = cfg.get("index", {}).get("params", {})
            model_name = cfg.get("retriever", {}).get("query_encoder", params.get("query_encoder", params.get("doc_encoder", "naver/splade_v2_distil")))
            device_pref = str(params.get("device", "auto"))
            max_len = int(params.get("max_query_length", params.get("max_doc_length", 512)))
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForMaskedLM.from_pretrained(model_name)
            if device_pref == "auto":
                device = "cuda" if hasattr(torch, "cuda") and torch.cuda.is_available() else "cpu"
            else:
                device = device_pref
            model.to(device)
            model.eval()
            def encode_query(q: str) -> Dict[int, float]:
                with torch.no_grad():
                    toks = tokenizer([q], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                    toks = {k: v.to(device) for k, v in toks.items()}
                    logits = model(**toks).logits
                    act = torch.log1p(torch.relu(logits))
                    w = torch.max(act, dim=1)[0][0].cpu()
                    nz = torch.nonzero(w > 0.0, as_tuple=False).flatten()
                    return {int(i): float(w[int(i)]) for i in nz.tolist()}
            for _qid, qtext in queries:
                t_q = time.time()
                qvec = encode_query(qtext)
                if not qvec:
                    results.append([])
                    latencies_ms.append((time.time() - t_q) * 1000.0)
                    continue
                scores_acc: Dict[int, float] = {}
                for tid, wq in qvec.items():
                    sl = term_to_slice.get(int(tid))
                    if sl is None:
                        continue
                    a, b = sl
                    for di, wd in zip(values_docs[a:b], values_scores[a:b]):
                        scores_acc[int(di)] = scores_acc.get(int(di), 0.0) + float(wq) * float(wd)
                if not scores_acc:
                    results.append([])
                    latencies_ms.append((time.time() - t_q) * 1000.0)
                    continue
                top = sorted(scores_acc.items(), key=lambda x: x[1], reverse=True)[:top_k]
                hits = [(str(doc_ids[di]), float(s)) for di, s in top]
                results.append(hits)
                latencies_ms.append((time.time() - t_q) * 1000.0)
    else:
        raise ValueError(f"Unsupported method: {method}")

    # Save retrieval results
    out_dir = cfg.get("output", {}).get("run_dir", ".")
    ensure_dir(out_dir)
    out_path = cfg.get("output", {}).get("results_path", os.path.join(out_dir, "retrieval.json"))
    p95 = float(np.percentile(np.asarray(latencies_ms, dtype=np.float32), 95)) if latencies_ms else None
    payload = {
        "method": method,
        "num_queries": len(queries),
        "p95_ms": p95,
        "results": [
            {"qid": queries[i][0], "hits": [{"docid": d, "score": s} for (d, s) in res]}
            for i, res in enumerate(results)
        ],
    }
    # Optional self-id metrics if corpus==queries dataset (heuristic)
    try:
        ds_cfg = cfg.get("dataset", {})
        ds_corpus = ds_cfg.get("corpus", ds_cfg)
        same_source = (ds_corpus.get("id") == ds_cfg.get("id") and ds_corpus.get("name") == ds_cfg.get("name") and ds_corpus.get("split") == ds_cfg.get("split"))
        if same_source and results:
            # Relevant docid is f"{qid}:0" given our passage_id format
            recall, mrr, ndcg = 0.0, 0.0, 0.0
            for i, res in enumerate(results):
                qid = str(queries[i][0])
                target = qid + ":0"
                rank = None
                for j, (docid, _s) in enumerate(res):
                    if str(docid) == target or str(docid).startswith(qid + ":"):
                        rank = j + 1
                        break
                if rank is not None:
                    recall += 1.0
                    mrr += 1.0 / float(rank)
                    # Binary relevance NDCG equals DCG/IDCG = (1/log2(1+rank)) / 1
                    ndcg += 1.0 / (math.log2(1.0 + float(rank)))
            n = max(1, len(results))
            payload["metrics_self_id"] = {
                "recall@k": recall / n,
                "mrr@k": mrr / n,
                "ndcg@k": ndcg / n,
            }
    except Exception:
        pass
    write_json(out_path, payload)
    print(f"Saved retrieval results to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal runner for BM25 + HDC (CPSE)")
    ap.add_argument("command", choices=["build-index", "retrieve", "analyze"])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = read_yaml(args.config)
    if args.command == "build-index":
        cmd_build_index(cfg)
    elif args.command == "retrieve":
        cmd_retrieve(cfg)
    elif args.command == "analyze":
        try:
            from modules.analysis import run as analysis_run
        except Exception:
            raise RuntimeError("modules/analysis.py not available; please keep the analyze block or provide the module")
        analysis_run(cfg)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()


