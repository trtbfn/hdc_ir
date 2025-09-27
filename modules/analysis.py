from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .utils import ensure_dir
from .datasets import load_scifact_qrels_from_zip


def run(cfg: Dict[str, Any]) -> None:
    out_dir = cfg.get("output", {}).get("run_dir", ".")
    res_path = cfg.get("output", {}).get("results_path", os.path.join(out_dir, "retrieval.json"))
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])
    top_k = len(results[0]["hits"]) if results and results[0].get("hits") else 0
    summary: Dict[str, Any] = {
        "method": data.get("method"),
        "num_queries": len(results),
        "top_k": top_k,
        "p95_ms": data.get("p95_ms"),
    }

    # Qrels-based metrics for BEIR datasets (e.g., SciFact)
    try:
        ds_cfg = cfg.get("dataset", {})
        cfg_ids = [
            str(ds_cfg.get("id") or ""),
            str((ds_cfg.get("corpus", {}) or {}).get("id") if isinstance(ds_cfg.get("corpus"), dict) else ""),
            str((ds_cfg.get("queries", {}) or {}).get("id") if isinstance(ds_cfg.get("queries"), dict) else ""),
        ]
        beir_id = next((s for s in cfg_ids if s.startswith("beir/")), None)
        qrels_map: Dict[str, set] = {}
        if beir_id:
            try:
                import ir_datasets  # type: ignore
                try:
                    irds = ir_datasets.load(beir_id + "/test")
                except Exception:
                    irds = ir_datasets.load(beir_id)
                for qr in irds.qrels_iter():
                    if getattr(qr, "relevance", 1) <= 0:
                        continue
                    qid = str(qr.query_id)
                    did = str(qr.doc_id)
                    qrels_map.setdefault(qid, set()).add(did)
            except Exception:
                qrels_map = {}
            if (not qrels_map) and ("scifact" in beir_id):
                qrels_map = load_scifact_qrels_from_zip()
        if beir_id:
            qrels_coverage = sum(1 for r in results if qrels_map.get(str(r.get("qid"))))
            qrels_hit = 0
            qrels_mrr = 0.0
            qrels_ndcg = 0.0
            qrels_nohit: List[str] = []
            qrels_debug: List[Dict[str, Any]] = []
            for r in results[:5]:
                qid = str(r.get("qid"))
                rel_set = sorted(list(qrels_map.get(qid, set())))[:5]
                pred_bases = []
                for h in r.get("hits", []):
                    d = str(h.get("docid"))
                    pred_bases.append(d.rsplit(":", 1)[0] if ":" in d else d)
                qrels_debug.append({"qid": qid, "rel_doc_ids": rel_set, "pred_doc_ids": pred_bases})
            for r in results:
                qid = str(r.get("qid"))
                rel_set = qrels_map.get(qid)
                if not rel_set:
                    continue
                rank = None
                for j, h in enumerate(r.get("hits", [])):
                    docid = str(h.get("docid"))
                    parts = docid.rsplit(":", 1)
                    base = parts[0] if len(parts) > 1 else docid
                    if base in rel_set:
                        rank = j + 1
                        break
                if rank is None:
                    if len(qrels_nohit) < 5:
                        qrels_nohit.append(qid)
                        if len(qrels_debug) < 5:
                            qrels_debug.append({
                                "qid": qid,
                                "rel_doc_ids": sorted(list(rel_set))[:5],
                                "pred_doc_ids": [
                                    (lambda d: (d.rsplit(":",1)[0] if ":" in d else d))(str(h.get("docid")))
                                    for h in r.get("hits", [])
                                ],
                            })
                    continue
                qrels_hit += 1
                qrels_mrr += 1.0 / float(rank)
                qrels_ndcg += 1.0 / (math.log2(1.0 + float(rank)))
            denom = max(1, sum(1 for q in results if qrels_map.get(str(q.get("qid")))))
            summary["metrics_qrels"] = {
                "recall@k": qrels_hit / denom,
                "mrr@k": qrels_mrr / denom,
                "ndcg@k": qrels_ndcg / denom,
                "sample_nohit_qids": qrels_nohit,
            }
            summary["qrels_info"] = {"coverage": qrels_coverage, "total_with_results": len(results)}
            if qrels_debug:
                summary["qrels_debug_samples"] = qrels_debug
    except Exception as e:
        try:
            summary["qrels_error"] = str(e)
            if results:
                sample_pred = []
                for r in results[:3]:
                    sample_pred.append({
                        "qid": str(r.get("qid")),
                        "pred_doc_ids": [
                            (lambda d: (d.rsplit(":",1)[0] if ":" in d else d))(str(h.get("docid")))
                            for h in r.get("hits", [])
                        ],
                    })
                summary["pred_debug_samples"] = sample_pred
        except Exception:
            pass

    print(json.dumps(summary, indent=2))
    ensure_dir(out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


