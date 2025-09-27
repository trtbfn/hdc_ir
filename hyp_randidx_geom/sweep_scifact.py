#!/usr/bin/env python3
# Runs multiple SciFact IR configs (padding / VSA model / stop-words), writes per-run reports.

import subprocess, sys
from pathlib import Path

PY = sys.executable
SCRIPT = "hyp_randidx_geom/hdc_ir_scifact.py"

OUT_DIR = Path("runs") / "hyp_randidx_geom"
REPORTS = OUT_DIR / "reports"
CSV_DIR  = OUT_DIR / "csv"
LOG_DIR  = OUT_DIR / "logs"
for d in [REPORTS, CSV_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---- base knobs (shared across all runs) ----
BASE = dict(
    dim=10000,
    passage_len=120,
    passage_overlap=30,
    top_k=10,
    max_pairs=1200,         # cap #pairs for speed; adjust as needed
    sample_interval=0.25,
    seed=42,
    block_size=64,          # BSBC block size (elements per block)
)

def launch(name, hv_model, pad_words, remove_stopwords):
    report_path = REPORTS / f"{name}.json"
    csv_path    = CSV_DIR  / f"{name}.csv"
    log_path    = LOG_DIR  / f"{name}.log"

    cmd = [
        PY, SCRIPT,
        "--hv_model", hv_model,
        "--dim", str(BASE["dim"]),
        "--pad_words", "true" if pad_words else "false",
        "--remove_stopwords", "true" if remove_stopwords else "false",
        "--passage_len", str(BASE["passage_len"]),
        "--passage_overlap", str(BASE["passage_overlap"]),
        "--top_k", str(BASE["top_k"]),
        "--max_pairs", str(BASE["max_pairs"]),
        "--seed", str(BASE["seed"]),
        "--report_json", str(report_path),
        "--metrics_csv", str(csv_path),
        "--log_file", str(log_path),
        "--sample_interval", str(BASE["sample_interval"]),
    ]
    if hv_model == "BSBC":
        cmd += ["--block_size", str(BASE["block_size"])]

    print(">>>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    jobs = []

    # ---- H1: Padding effect ----
    jobs += [
        ("h1_pad_true_MAP_stop_true",   "MAP",  True,  True),
        ("h1_pad_false_MAP_stop_true",  "MAP",  False, True),
        ("h1_pad_true_BSC_stop_true",   "BSC",  True,  True),
        ("h1_pad_false_BSC_stop_true",  "BSC",  False, True),
        ("h1_pad_true_BSBC_stop_true",  "BSBC", True,  True),
        ("h1_pad_false_BSBC_stop_true", "BSBC", False, True),
    ]

    # ---- H2: Model resource usage ----
    jobs += [
        ("h2_model_MAP_pad_true_stop_true",  "MAP",  True, True),
        ("h2_model_BSC_pad_true_stop_true",  "BSC",  True, True),
        ("h2_model_BSBC_pad_true_stop_true", "BSBC", True, True),
    ]

    # ---- H3: Stop-word removal ----
    jobs += [
        ("h3_stop_true_MAP_pad_true",   "MAP",  True, True),
        ("h3_stop_false_MAP_pad_true",  "MAP",  True, False),
        ("h3_stop_true_BSC_pad_true",   "BSC",  True, True),
        ("h3_stop_false_BSC_pad_true",  "BSC",  True, False),
        ("h3_stop_true_BSBC_pad_true",  "BSBC", True, True),
        ("h3_stop_false_BSBC_pad_true", "BSBC", True, False),
    ]

    # de-duplicate
    seen = set()
    uniq = []
    for j in jobs:
        if j[0] in seen:
            continue
        uniq.append(j)
        seen.add(j[0])

    for name, model, pad, sw in uniq:
        launch(name, model, pad, sw)

    print(f"Done. Reports @ {REPORTS.resolve()}")

if __name__ == "__main__":
    main()
