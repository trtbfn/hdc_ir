# HDC IR on SciFact — End-to-End Indexing, Retrieval & Profiling (CPU-only)

Inspired by article ["Language Geometry using Random Indexing"](https://redwood.berkeley.edu/wp-content/uploads/2020/08/JoshiEtAl-QI2016-language-geometry-copy.pdf)

This project builds a **hyperdimensional computing (HDC)**–based information retrieval (IR) pipeline over **SciFact** claims and evidence abstracts. It encodes text with **3-gram hypervectors** (using TorchHD’s `bind_sequence` + `multiset`), chunks abstracts into **passages**, builds a **flat index**, and evaluates with **Recall@K / MRR@K / nDCG@K**. Each run logs **stage-by-stage** CPU/RAM usage and runtime, producing a **self-contained JSON report**.

* **TorchHD ops:** `bind_sequence` (binding-based n-gram composition) and `multiset` (bundling/superposition). ([torchhd.readthedocs.io][1])
* **SciFact dataset:** expert-written scientific claims paired with evidence-containing abstracts. ([Hugging Face][2])
* **Tokenization:** spaCy (`is_alpha`, `is_stop`). ([spacy.io][3])
* **Profiling:** CPU%/RSS via psutil; peak RSS via `ru_maxrss`; wall time via `time.perf_counter()`. ([psutil.readthedocs.io][4])

---

## What’s included

* `hdc_ir_scifact.py` — **single-run** pipeline on SciFact:

  * loads claims & abstracts, creates **passages** (sliding window),
  * **encodes** queries/passages into hypervectors (3-grams),
  * **builds** a flat (brute-force) inner-product index,
  * **retrieves** and computes IR metrics,
  * **profiles** each stage (time, avg/peak CPU, avg/peak RSS, OS peak RSS),
  * writes one **JSON report** (plus optional per-stage CSV and log).

* `sweep_scifact.py` — orchestrates **multiple configurations** (see “Hypotheses we test”) and writes **one report per config** into `runs/reports/`.

> TorchHD’s random embedding supports VSA families including **MAP**, **BSC**, and **BSBC**, which we sweep over. ([torchhd.readthedocs.io][5])

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install torch torchhd datasets spacy psutil pyyaml
python -m spacy download en_core_web_sm
```

Everything runs **on CPU**.

---

## Quick start

Run a single configuration on SciFact (default settings shown; tune as needed):

```bash
python hdc_ir_scifact.py \
  --hv_model MAP --dim 10000 \
  --pad_words true \
  --remove_stopwords true \
  --passage_len 120 --passage_overlap 30 \
  --top_k 10 --max_pairs 1200 \
  --report_json runs/reports/example.json \
  --metrics_csv runs/csv/example.csv \
  --log_file runs/logs/example.log
```

Results appear under `runs/` (report JSON, optional CSV + log).

---

## Hypotheses we test (via sweeps)

Use the ready-made sweep runner:

```bash
python sweep_scifact.py
```

It creates a set of **named configurations** to let you manually compare reports for these questions:

1. **Padding effect**
   *Does adding boundary padding to words (e.g., `##word##`) change IR metrics?*
   → Compare runs where `--pad_words true` vs `false`.

2. **Resource footprint by VSA model**
   *How do **MAP**, **BSC**, **BSBC** differ in RAM, CPU, and runtime per stage?*
   → Compare `--hv_model MAP|BSC|BSBC` (all else held equal).

3. **Stop-word removal**
   *Does removing stop words change IR metrics?*
   → Compare `--remove_stopwords true` vs `false` (applied to both queries and passages via spaCy token flags). ([spacy.io][3])

Each run emits a **separate JSON report**; you can eyeball/aggregate later. No code decides the hypotheses for you.

---

## How the pipeline works

1. **Data (SciFact).** We pair each claim with its evidence abstract (SUPPORT/REFUTE) from the HF dataset. Abstracts are split into **overlapping passages** (fixed word windows). ([Hugging Face][2])
2. **Tokenization.** We use spaCy (`en_core_web_sm`) and keep alphabetic tokens; optional stop-word removal via `Token.is_stop`. ([spacy.io][3])
3. **HDC encoding (3-grams).**
   For each word (optionally padded with boundary markers), we build character **3-grams** and compose them using `bind_sequence` (binding-based sequence; internally permutes early elements), then **bundle** all 3-grams with `multiset`. Document/passages are bundled over word-level vectors. ([torchhd.readthedocs.io][1])
4. **Index & retrieval.** We use a **flat** inner-product index (exact search on CPU).
5. **Metrics.** We report **Recall@K**, **MRR@K**, and **nDCG@K** at your chosen K (default 10), standard in IR.
6. **Profiling.** For each stage, we record:

   * **Wall time:** `time.perf_counter()` (high-resolution timer). ([Python documentation][6])
   * **CPU%:** `psutil.Process().cpu_percent(...)`. Note psutil’s process CPU% can report 100% for a fully busy process on multi-core; we also track a normalized “total capacity” figure for easier comparisons. ([psutil.readthedocs.io][4])
   * **Memory:** RSS via `psutil.Process().memory_info().rss` and OS **peak RSS** via `ru_maxrss` (kilobytes on Linux). ([psutil.readthedocs.io][4])

---

## Outputs (per run)

* **JSON report** (path configurable; default `run_report.json`) containing:

  * `config` (all knobs used),
  * `environment` (versions, CPU count, total RAM),
  * `stages[]` — one row per pipeline stage:

    ```json
    {
      "stage": "encode_passages",
      "time_sec": 2.314,
      "cpu_avg_total_pct": 62.5,
      "cpu_peak_total_pct": 97.2,
      "cpu_avg_raw_pct": 500.0,
      "cpu_peak_raw_pct": 777.6,
      "rss_avg_bytes": 7340032,
      "rss_peak_bytes": 9437184,
      "os_peak_bytes": 12582912,
      "samples": 9,
      "sample_interval_sec": 0.25
    }
    ```
  * `results` — IR counts + metrics in your requested nesting:

    ```json
    {
      "retriever": {
        "top_k": 10,
        "metrics": {
          "binary": {
            "bipolar": { "recall@10": 0.0367, "mrr@10": 0.0252, "ndcg@10": 0.0305 }
          }
        }
      },
      "counts": { "pairs": 1200, "passages": 9800, "dim": 10000 }
    }
    ```

    > Key name is `"bipolar"` for **MAP/BSC**, and `"bsbc"` for **BSBC** (matching the VSA family). ([torchhd.readthedocs.io][5])
* **CSV (optional):** per-stage rows (same fields as `stages[]`), handy for spreadsheets.
* **Log (optional):** stage summaries and progress.

All artifacts are placed under `runs/` by the sweep script.

---

## Configuration you’ll likely tweak

* **Model & encoding**

  * `--hv_model {MAP|BSC|BSBC}`; `--dim 8000|10000|...` (embedding dimensionality). ([torchhd.readthedocs.io][5])
  * `--pad_words true|false` (whether to add boundary markers per word).
  * `--remove_stopwords true|false` (spaCy stop list). ([spacy.io][3])
* **Passages**

  * `--passage_len`, `--passage_overlap` (word units).
* **Eval**

  * `--top_k` (e.g., 10), `--max_pairs` (cap pairs for faster sweeps).
* **Profiling**

  * `--sample_interval` (e.g., 0.25s), `--metrics_csv`, `--log_file`, `--report_json`.

---

## Notes & references

* **TorchHD**: library for hyperdimensional computing / vector symbolic architectures (VSA). See encodings and structures; `bind_sequence` & `multiset` are the core ops we rely on. ([torchhd.readthedocs.io][7])
* **Random embeddings & VSA choices**: `MAP`, `BSC`, `BSBC` (and others) are supported by `torchhd.embeddings.Random`. ([torchhd.readthedocs.io][5])
* **SciFact**: dataset card (HF) and original paper for task definition. ([Hugging Face][2])
* **spaCy token attributes**: `Token.is_stop`, `Token.is_alpha`. ([spacy.io][3])
* **Profiling**: psutil (CPU/memory), `ru_maxrss` semantics (Linux KiB), Python timer. ([GitHub][8])

---

## Reproducibility tips

* Fix `--seed` when you compare configs.
* Keep `--max_pairs`, passage windowing, and `--dim` constant when isolating **padding** or **stop-word** effects.
* Resource comparisons (MAP vs BSC vs BSBC) are most meaningful when all other knobs match.

---

## Limitations

* The index is **flat** (exact) for simplicity; for larger corpora, consider a CPU **FAISS** index (not required here).
* Metrics are **@K** for a single positive per query (first relevant hit).

