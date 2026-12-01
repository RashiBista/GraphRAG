"""
graphrag_utils.py — shared helpers for every Hybrid GraphRAG notebook.

Each notebook downloads this file in its first cell, so a fix made here
reaches every notebook. Nothing in here is specific to one notebook.

Sections
  1. Paths      – where each corpus lives on Google Drive
  2. JSONL I/O  – the file format every notebook reads and writes
  3. LLM        – Groq client + a call that waits and retries on rate limits
  4. Metrics    – answer scoring used by the evaluation notebook
  5. Text       – small helpers (slugify)
"""

import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------

IN_COLAB = "google.colab" in sys.modules

# On Colab the project lives on Google Drive. Anywhere else (e.g. testing on
# your own machine) set the GRAPHRAG_ROOT environment variable instead.
PROJECT_ROOT = Path(
    os.environ.get("GRAPHRAG_ROOT", "/content/drive/MyDrive/HybridGraphRAG")
)


def mount_drive():
    """Mount Google Drive on Colab (does nothing elsewhere)."""
    if IN_COLAB and not Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    return PROJECT_ROOT


def corpus_paths(corpus):
    """
    Every file of one corpus, in one place. Every notebook uses these names,
    so they always agree on where things are.

        p = corpus_paths("my_docs")
        p.chunks   -> .../corpora/my_docs/chunks.jsonl
    """
    root = PROJECT_ROOT / "corpora" / corpus
    p = SimpleNamespace(
        root=root,
        raw=root / "raw",                            # input files (01)
        documents=root / "documents.jsonl",          # 01: one row per file
        chunks=root / "chunks.jsonl",                # 01: one row per chunk
        questions=root / "questions.jsonl",          # 01b: 2Wiki only
        emb=root / "emb.npy",                        # 02
        emb_meta=root / "emb_meta.json",             # 02
        graph_records=root / "graph_records.jsonl",  # 03
        extraction_usage=root / "extraction_usage.jsonl",  # 03
        graph=root / "graph.json",                   # 04
        entity_index=root / "entity_index.json",     # 04
        communities=root / "communities.jsonl",      # 05
        results=root / "results",                    # 07
    )
    root.mkdir(parents=True, exist_ok=True)
    p.raw.mkdir(exist_ok=True)
    p.results.mkdir(exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# 2. JSONL I/O  (one JSON object per line)
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path, records):
    """Overwrite `path` with `records`."""
    with Path(path).open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)


def append_jsonl(path, record):
    """Add one record to the end of `path` (used for resumable runs)."""
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 3. LLM (Groq)
# ---------------------------------------------------------------------------

DEFAULT_LLM = "openai/gpt-oss-20b"


def get_groq_client():
    """Read GROQ_API_KEY from Colab Secrets (or the environment) and connect."""
    from groq import Groq

    key = os.environ.get("GROQ_API_KEY")
    if not key and IN_COLAB:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY not found. Add it to Colab Secrets.")
    return Groq(api_key=key)


def chat_with_retry(client, max_attempts=8, **kwargs):
    """
    client.chat.completions.create(**kwargs), but waits and retries when Groq
    says we are going too fast (HTTP 429). Other errors are raised at once.
    """
    from groq import RateLimitError

    for attempt in range(max_attempts):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            wait = 3 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Still rate limited after {max_attempts} attempts")


# ---------------------------------------------------------------------------
# 4. Answer metrics (same definitions as the vector-baseline notebook)
# ---------------------------------------------------------------------------

def normalize_answer(s):
    """Lowercase, punctuation -> space, drop a/an/the, squeeze spaces."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def contains_match(pred, gold):
    """1 if the gold answer appears as a whole phrase inside the prediction."""
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not g or not p:
        return 0.0
    return float(any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1)))


# ---------------------------------------------------------------------------
# 5. Text helpers
# ---------------------------------------------------------------------------

def slugify(text, max_len=40):
    """'Behavioural Models (2002).pdf' -> 'behavioural_models_2002_pdf'"""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len] or "doc"
