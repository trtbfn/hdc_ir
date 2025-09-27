from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import torch  # type: ignore
    from transformers import AutoTokenizer, AutoModelForMaskedLM  # type: ignore
except Exception:
    torch = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModelForMaskedLM = None  # type: ignore

from .utils import ensure_dir, write_json


def build_index(passages: List[Dict[str, Any]], out_index: str, params: Dict[str, Any], lang: str) -> None:
    if AutoTokenizer is None or AutoModelForMaskedLM is None:
        raise RuntimeError("transformers and torch are required for SPLADE: pip install transformers torch --upgrade")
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
                    vec = {int(idx): float(w[int(idx)]) for idx in nz.tolist()}
                out.append(vec)
            return out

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


def retrieve(out_index: str, queries: List[Tuple[str, str]], top_k: int, cfg: Dict[str, Any]) -> List[List[Tuple[str, float]]]:
    if AutoTokenizer is None or AutoModelForMaskedLM is None:
        raise RuntimeError("transformers and torch are required for SPLADE: pip install transformers torch --upgrade")
    keys = np.load(os.path.join(out_index, "post_keys.npy"))
    offsets = np.load(os.path.join(out_index, "post_offsets.npy"))
    values_docs = np.load(os.path.join(out_index, "post_docids.npy"))
    values_scores = np.load(os.path.join(out_index, "post_scores.npy"))
    doc_ids = json.load(open(os.path.join(out_index, "doc_ids.json"), "r", encoding="utf-8"))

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
            logits = model(**toks).logits  # (1, L, V)
            act = torch.log1p(torch.relu(logits))
            w = torch.max(act, dim=1)[0][0].cpu()  # (V,)
            nz = torch.nonzero(w > 0.0, as_tuple=False).flatten()
            return {int(i): float(w[int(i)]) for i in nz.tolist()}

    results: List[List[Tuple[str, float]]] = []
    for _qid, qtext in queries:
        qvec = encode_query(qtext)
        if not qvec:
            results.append([])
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
            continue
        top = sorted(scores_acc.items(), key=lambda x: x[1], reverse=True)[:top_k]
        hits = [(str(doc_ids[di]), float(s)) for di, s in top]
        results.append(hits)
    return results


