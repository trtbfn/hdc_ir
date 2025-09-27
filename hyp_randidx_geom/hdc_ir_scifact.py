#!/usr/bin/env python3
# CPU-only IR pipeline on SciFact with stage profiling + JSON report.

from __future__ import annotations
from typing import List, Dict, Optional
import argparse, json, os, sys, logging, platform, statistics as stats, threading, time
from time import perf_counter

import psutil
try:
    import resource  # not on Windows
except Exception:
    resource = None

import torch
import spacy
import torchhd as thd
from datasets import load_dataset

# ---------- constants ----------
DEVICE = torch.device("cpu")
ALPHABET_LEN = 26
PAD_IDX = ALPHABET_LEN
PAD_CHAR = "#"
VSA_CHOICES = {"MAP", "BSC", "BSBC"}

# ---------- tiny utils ----------
def human_bytes(n: Optional[int]) -> str:
    if n is None:
        return "n/a"
    step = 1024.0
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    i = 0
    n = float(n)
    while n >= step and i < len(units) - 1:
        n /= step
        i += 1
    return f"{n:.2f} {units[i]}"

def get_ru_maxrss_bytes() -> Optional[int]:
    if resource is None:
        try:
            pmem = psutil.Process(os.getpid()).memory_info()
            return getattr(pmem, "peak_wset", None)
        except Exception:
            return None
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        mx = int(ru.ru_maxrss)
        if sys.platform.startswith("linux"):
            return mx * 1024
        return mx
    except Exception:
        return None

class StageProfiler:
    def __init__(self, name: str, logger: logging.Logger, sample_interval: float = 0.25,
                 csv_path: Optional[str] = None, stage_sink: list | None = None):
        self.name = name
        self.logger = logger
        self.sample_interval = float(sample_interval)
        self.csv_path = csv_path
        self.stage_sink = stage_sink
        self.proc = psutil.Process(os.getpid())
        self.num_cpus = psutil.cpu_count(logical=True) or 1
        self._stop = threading.Event()
        self._cpu = []
        self._rss = []
        self._thr = threading.Thread(target=self._sample, daemon=True)
        self.t0 = None
        self.t1 = None

    def _sample(self):
        while not self._stop.is_set():
            try:
                cpu_raw = self.proc.cpu_percent(interval=None)
                rss = self.proc.memory_info().rss
                self._cpu.append(cpu_raw)
                self._rss.append(rss)
            except Exception:
                pass
            time.sleep(self.sample_interval)

    def __enter__(self):
        try:
            self.proc.cpu_percent(interval=None)
        except Exception:
            pass
        self.t0 = perf_counter()
        self._thr.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thr.join(timeout=2.0)
        self.t1 = perf_counter()
        dur = (self.t1 - self.t0) if (self.t1 and self.t0) else float("nan")
        raw_avg = stats.fmean(self._cpu) if self._cpu else 0.0
        raw_peak = max(self._cpu) if self._cpu else 0.0
        tot_avg = max(0.0, min(100.0, raw_avg / self.num_cpus))
        tot_peak = max(0.0, min(100.0, raw_peak / self.num_cpus))
        rss_avg = int(stats.fmean(self._rss)) if self._rss else 0
        rss_peak = int(max(self._rss)) if self._rss else 0
        ru_peak = get_ru_maxrss_bytes()
        rec = {
            "stage": self.name,
            "time_sec": round(dur, 6),
            "cpu_avg_total_pct": round(tot_avg, 3),
            "cpu_peak_total_pct": round(tot_peak, 3),
            "cpu_avg_raw_pct": round(raw_avg, 3),
            "cpu_peak_raw_pct": round(raw_peak, 3),
            "rss_avg_bytes": rss_avg,
            "rss_peak_bytes": rss_peak,
            "os_peak_bytes": ru_peak,
            "samples": len(self._cpu),
            "sample_interval_sec": self.sample_interval,
        }
        self.logger.info(
            f"[STAGE] {self.name} | time={dur:.3f}s | CPU={tot_avg:.1f}/{tot_peak:.1f}% "
            f"(raw {raw_avg:.1f}/{raw_peak:.1f}%) | RSS={human_bytes(rss_avg)}/{human_bytes(rss_peak)} "
            f"| OS_peak={human_bytes(ru_peak)} | samples={len(self._cpu)} | Δ={self.sample_interval:.2f}s"
        )
        if self.csv_path:
            header = [
                "stage", "time_sec",
                "cpu_avg_total_pct", "cpu_peak_total_pct",
                "cpu_avg_raw_pct", "cpu_peak_raw_pct",
                "rss_avg_bytes", "rss_peak_bytes", "os_peak_bytes",
                "samples", "sample_interval_sec"
            ]
            write_header = not os.path.exists(self.csv_path)
            try:
                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    import csv as _csv
                    w = _csv.writer(f)
                    if write_header:
                        w.writerow(header)
                    w.writerow([rec[k] for k in header])
            except Exception as e:
                self.logger.warning(f"CSV write failed: {e}")
        if self.stage_sink is not None:
            self.stage_sink.append(rec)

# ---------- HDC encoder (ord()%26; bind_sequence + multiset) ----------
class TextEncoder:
    def __init__(self, hv_table: torch.Tensor, alphabet_len: int, pad_idx: int,
                 pad_words: bool, device: torch.device):
        self.hv_table = hv_table
        self.alphabet_len = alphabet_len
        self.pad_idx = pad_idx
        self.pad_words = pad_words
        self.device = device
        self.dim = hv_table.size(1)

    @torch.no_grad()
    def _char_hv(self, ch: str) -> torch.Tensor:
        ch = ch.lower()
        idx = (ord(ch) % self.alphabet_len) if ch.isalpha() else self.pad_idx
        return self.hv_table[idx]

    @torch.no_grad()
    def encode_word(self, word: str) -> torch.Tensor:
        s = (PAD_CHAR * 2 + word + PAD_CHAR * 2) if self.pad_words else word
        tri = []
        for i in range(max(0, len(s) - 2)):
            a = self._char_hv(s[i]).clone()
            b = self._char_hv(s[i + 1])
            c = self._char_hv(s[i + 2])
            v = a.permute(1).bind(b)
            v = v.permute(1).bind(c)
            tri.append(v)
        if not tri:
            # preserve TorchHD tensor type (e.g., BSBC) by cloning and zeroing
            return self.hv_table[0].clone().zero_()
        # Bundle all trigrams iteratively to preserve subclass type
        acc = tri[0]
        for t in tri[1:]:
            acc = thd.bundle(acc, t)
        return acc

    @torch.no_grad()
    def encode_document(self, words: List[str]) -> torch.Tensor:
        ws = [self.encode_word(w) for w in words if w.strip()]
        if not ws:
            return self.hv_table[0].clone().zero_()
        # Bundle word vectors iteratively; cast to float32 for downstream assignment
        acc = ws[0]
        for wv in ws[1:]:
            acc = thd.bundle(acc, wv)
        return acc.to(dtype=torch.float32)

# ---------- spaCy tokenizer (is_alpha / is_stop) ----------
def build_tokenizer():
    # Disable components we don't need (and to avoid W108 warnings).
    return spacy.load(
        "en_core_web_sm",
        disable=["parser", "ner", "tagger", "attribute_ruler", "lemmatizer"]
    )

def tokenize(nlp, text: str, remove_stopwords: bool = True) -> List[str]:
    doc = nlp(text if text else "")
    out = []
    for t in doc:
        if not t.text.strip():
            continue
        if not t.is_alpha:
            continue
        if remove_stopwords and t.is_stop:
            continue
        out.append(t.text)
    return out

# ---------- passages, retrieval metrics ----------
def make_passages(nlp, text: str, chunk: int, overlap: int) -> List[str]:
    toks = [t.text for t in nlp(text if text else "") if t.text.strip()]
    if not toks:
        return []
    step = max(1, chunk - overlap)
    out = []
    for i in range(0, len(toks), step):
        seg = " ".join(toks[i:i + chunk])
        if seg.strip():
            out.append(seg)
        if i + chunk >= len(toks):
            break
    return out

@torch.no_grad()
def retriever_metrics(q_vecs: torch.Tensor, p_vecs: torch.Tensor,
                      rel_rows: List[List[int]], k: int = 10) -> Dict[str, float]:
    sims = q_vecs @ p_vecs.T
    ranks = torch.argsort(sims, dim=1, descending=True)
    import math
    Nq = q_vecs.size(0)
    hits = 0
    mrr = 0.0
    ndcg = 0.0
    for i in range(Nq):
        rel = set(rel_rows[i])
        row = ranks[i].tolist()
        pos = next((r for r, c in enumerate(row) if c in rel), None)
        if pos is not None and pos < k:
            hits += 1
            mrr += 1.0 / (pos + 1)
            ndcg += 1.0 / math.log2((pos + 2))  # DCG with 1/log2(rank+1); rank is 1-based
    return {
        f"recall@{k}": hits / max(1, Nq),
        f"mrr@{k}": mrr / max(1, Nq),
        f"ndcg@{k}": ndcg / max(1, Nq),
    }

# ---------- CLI ----------
def get_parser():
    p = argparse.ArgumentParser("SciFact HDC IR (CPU) with profiling & JSON report")
    # core knobs
    p.add_argument("--hv_model", choices=sorted(VSA_CHOICES), default="MAP")
    p.add_argument("--dim", type=int, default=10_000)
    p.add_argument("--pad_words", type=str, choices=["true", "false"], default="true")
    p.add_argument("--remove_stopwords", type=str, choices=["true", "false"], default="true")
    p.add_argument("--seed", type=int, default=42)
    # passages + eval size
    p.add_argument("--passage_len", type=int, default=120)
    p.add_argument("--passage_overlap", type=int, default=30)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--max_pairs", type=int, default=1000, help="cap # (claim,abstract) pairs for speed")
    # IO / metrics
    p.add_argument("--report_json", type=str, default="run_report.json")
    p.add_argument("--metrics_csv", type=str, default=None)
    p.add_argument("--log_file", type=str, default=None)
    p.add_argument("--sample_interval", type=float, default=0.25)
    # BSBC-specific
    p.add_argument("--block_size", type=int, default=64, help="BSBC block size (elements per block)")
    return p

def as_bool(s: str) -> bool:
    return s.lower() in {"1", "true", "t", "yes", "y"}

def main():
    args = get_parser().parse_args()
    torch.manual_seed(int(args.seed))

    logger = logging.getLogger("scifact-ir")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(sh)
    if args.log_file:
        fh = logging.FileHandler(args.log_file, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)

    stages = []
    report = {
        "config": {
            "hv_model": args.hv_model,
            "dim": args.dim,
            "pad_words": as_bool(args.pad_words),
            "remove_stopwords": as_bool(args.remove_stopwords),
            "seed": int(args.seed),
            "passages": {"len": args.passage_len, "overlap": args.passage_overlap},
            "retriever": {"top_k": args.top_k},
            "device": "cpu",
            "block_size": (int(args.block_size) if args.hv_model == "BSBC" else None),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_logical_count": psutil.cpu_count(logical=True),
            "ram_total_bytes": psutil.virtual_memory().total,
            "torch": torch.__version__,
            "torchhd": getattr(thd, "__version__", "unknown"),
            "spacy": spacy.__version__,
            "dataset": "allenai/scifact",
        },
        "stages": stages,
        "results": {},
        "artifacts": {
            "metrics_csv": args.metrics_csv,
            "log_file": args.log_file,
            "report_json": args.report_json,
        },
    }

    with StageProfiler("build_tokenizer", logger, args.sample_interval, args.metrics_csv, stages):
        nlp = build_tokenizer()

    # load SciFact (claims + corpus) and pair each claim with its evidence doc (SUPPORT/REFUTE)
    with StageProfiler("load_scifact", logger, args.sample_interval, args.metrics_csv, stages):
        claims = load_dataset("allenai/scifact", "claims", split="train", trust_remote_code=True)
        corpus = load_dataset("allenai/scifact", "corpus", split="train", trust_remote_code=True)
        doc_map = {
            int(r["doc_id"]): " ".join(r["abstract"]) if isinstance(r["abstract"], list) else str(r["abstract"])
            for r in corpus
        }
        pairs = []
        for r in claims:
            did = r.get("evidence_doc_id")
            lab = r.get("evidence_label")
            if did is None or lab not in {"SUPPORT", "REFUTE"}:
                continue
            did = int(did)
            if did not in doc_map:
                continue
            pairs.append((r["claim"], doc_map[did]))
        if args.max_pairs:
            pairs = pairs[: args.max_pairs]

    with StageProfiler("init_hv_table", logger, args.sample_interval, args.metrics_csv, stages):
        hv_kwargs = {}
        if args.hv_model == "BSBC":
            hv_kwargs["block_size"] = int(args.block_size)  # required for BSBC random HVs
        # Keep TorchHD tensor subclass (e.g., BSBC) intact; do not call .to() which may strip type
        hv_table = thd.random(ALPHABET_LEN + 1, int(args.dim), args.hv_model, **hv_kwargs)
        encoder = TextEncoder(hv_table, ALPHABET_LEN, PAD_IDX, pad_words=as_bool(args.pad_words), device=DEVICE)

    # build passages for each abstract; remember which (claim,abstract) pair owns which passage row
    with StageProfiler("build_passages", logger, args.sample_interval, args.metrics_csv, stages):
        passage_texts = []
        passage_owner = []
        for i, (_, abs_text) in enumerate(pairs):
            for seg in make_passages(nlp, abs_text, args.passage_len, args.passage_overlap):
                passage_texts.append(seg)
                passage_owner.append(i)

    with StageProfiler("encode_passages", logger, args.sample_interval, args.metrics_csv, stages):
        P = len(passage_texts)
        D = int(args.dim)
        p_mat = torch.empty((P, D), dtype=torch.float32)
        for idx, seg in enumerate(passage_texts):
            words = tokenize(nlp, seg, remove_stopwords=as_bool(args.remove_stopwords))
            p_mat[idx] = encoder.encode_document(words)

    with StageProfiler("encode_queries", logger, args.sample_interval, args.metrics_csv, stages):
        N = len(pairs)
        D = int(args.dim)
        q_mat = torch.empty((N, D), dtype=torch.float32)
        for i, (q, _) in enumerate(pairs):
            q_mat[i] = encoder.encode_document(tokenize(nlp, q, remove_stopwords=as_bool(args.remove_stopwords)))

    with StageProfiler("map_relevance", logger, args.sample_interval, args.metrics_csv, stages):
        rel = [[] for _ in range(N)]
        for row, owner in enumerate(passage_owner):
            rel[owner].append(row)

    with StageProfiler("retrieve_eval", logger, args.sample_interval, args.metrics_csv, stages):
        metrics = retriever_metrics(q_mat, p_mat, rel_rows=rel, k=int(args.top_k))
        fam = "bipolar" if args.hv_model in {"MAP", "BSC"} else "bsbc"
        report["results"] = {
            "retriever": {"top_k": int(args.top_k), "metrics": {"binary": {fam: metrics}}},
            "counts": {"pairs": N, "passages": len(passage_texts), "dim": D},
        }

    report["stages"] = stages
    os.makedirs(os.path.dirname(args.report_json) or ".", exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"[REPORT] {args.report_json}")

if __name__ == "__main__":
    main()
