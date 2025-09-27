from __future__ import annotations

import json
import math
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zipfile import ZipFile

import numpy as np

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


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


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
                line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
            except Exception:
                line = raw
            line = str(line).strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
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
    import urllib.request as _url
    with _url.urlopen(url) as resp:
        data = resp.read()
    qrels_map: Dict[str, set] = {}
    with ZipFile(BytesIO(data)) as zf:
        candidates = [n for n in zf.namelist() if "/qrels/" in n and n.endswith(".tsv")]
        if not candidates:
            return qrels_map
        path = None
        for n in candidates:
            if n.endswith("/test.tsv"):
                path = n
                break
        if path is None:
            path = candidates[0]
        with zf.open(path) as fh:
            for raw in fh:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line.lower().startswith("#") or line.lower().startswith("qid"):
                    continue
                parts = line.split()
                if len(parts) == 3:
                    qid, did, rel = parts
                elif len(parts) >= 4:
                    qid, _q0, did, rel = parts[0], parts[1], parts[2], parts[3]
                else:
                    continue
                try:
                    rel_val = int(rel)
                except Exception:
                    try:
                        rel_val = int(float(rel))
                    except Exception:
                        rel_val = 0
                if rel_val <= 0:
                    continue
                qrels_map.setdefault(str(qid), set()).add(str(did))
    return qrels_map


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
    if hf_id == "allenai/scifact":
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
            try:
                irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
            except Exception:
                raise RuntimeError("Failed to fetch SciFact JSONL remotely and ir_datasets not installed. pip install ir_datasets")
            irds = irds_pkg.load("beir/scifact")
            if split == "corpus":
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
        try:
            irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
        except Exception:
            raise RuntimeError("ir_datasets is required for BEIR datasets: pip install ir_datasets")
        try:
            irds = irds_pkg.load(hf_id)
        except Exception:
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
        ds = load_dataset(hf_id, name=name, split=split) if name else load_dataset(hf_id, split=split)
        if random_sample and hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=shuffle_seed)
    passages: List[Dict[str, Any]] = []
    docs_added = 0
    for ex_idx, ex in enumerate(ds):
        if filter_field is not None:
            if str(ex.get(filter_field)) != str(filter_equals):
                continue
        did_val = ex.get(id_field) if id_field in ex else None
        if did_val is None or str(did_val) in ("", "None"):
            did_val = ex.get("docid") or ex.get("_id") or ex.get("id") or ex_idx
        did = str(did_val)
        title_val = None
        if title_field and title_field in ex:
            title_val = ex.get(title_field)
        if title_val is None:
            title_val = ex.get("title") or ex.get("doc_title")
        title = str(title_val or "")
        url_val = None
        if url_field and url_field in ex:
            url_val = ex.get(url_field)
        if url_val is None:
            url_val = ex.get("url") or ex.get("source") or ex.get("doi")
        url = str(url_val or "")
        txt = ex.get(text_field) or ex.get("text") or ex.get("abstract") or ex.get("contents") or ex.get("document")
        if txt is None or str(txt).strip() == "":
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


def derive_queries(cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
    ds_cfg = cfg.get("dataset", {})
    ds_queries = ds_cfg.get("queries", ds_cfg)
    hf_id = ds_queries.get("id")
    name = ds_queries.get("name")
    split = ds_queries.get("split", ds_cfg.get("split", "validation"))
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
            irds = None
            try:
                irds = irds_pkg.load(beir_id + "/test")
            except Exception:
                irds = irds_pkg.load(beir_id)
            return [(str(q.query_id), str(q.text)) for q in irds.queries_iter()]
    except Exception:
        pass
    if load_dataset is None:
        raise RuntimeError("datasets is required: pip install datasets")
    queries: List[Tuple[str, str]] = []
    if (hf_id == "allenai/scifact" and split == "claims") or (hf_id == "beir/scifact" and split == "queries"):
        urls = [
            "https://raw.githubusercontent.com/allenai/scifact/master/data/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/main/data/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/master/data/release/claims.jsonl",
            "https://raw.githubusercontent.com/allenai/scifact/main/data/release/claims.jsonl",
        ]
        recs = []
        try:
            if hf_id == "allenai/scifact":
                recs = try_load_first_jsonl(urls)
            else:
                irds_pkg = ir_datasets if ir_datasets is not None else __import__("ir_datasets")
                irds = irds_pkg.load("beir/scifact/test")
                recs = [{"_id": q.query_id, "text": q.text} for q in irds.queries_iter()]
        except Exception:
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


