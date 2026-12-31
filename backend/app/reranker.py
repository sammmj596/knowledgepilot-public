"""Cross-encoder reranker (BAAI/bge-reranker-v2-m3), loaded on first use.

torch and transformers are imported only when reranking is switched on, so the app starts without them otherwise.
The scoring matches the evaluation worker: query and passage as a pair, 512 tokens, higher score first, ties by
original position.
"""
from __future__ import annotations

from threading import Lock

from app.config import RERANK_MODEL, RERANK_REVISION

MAX_LENGTH = 512

_lock = Lock()
_loaded: tuple | None = None


def _load() -> tuple:
    global _loaded
    with _lock:
        if _loaded is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL, revision=RERANK_REVISION)
            model = AutoModelForSequenceClassification.from_pretrained(
                RERANK_MODEL, revision=RERANK_REVISION, dtype=torch.float32).eval().to(device)
            _loaded = (torch, tokenizer, model, device)
        return _loaded


def scores(query: str, texts: list[str]) -> list[float]:
    torch, tokenizer, model, device = _load()
    batch = tokenizer([[query, t] for t in texts], padding=True, truncation=True, max_length=MAX_LENGTH,
                      return_tensors="pt").to(device)
    with torch.no_grad():
        values = model(**batch).logits.view(-1).float().cpu().tolist()
    if len(values) != len(texts) or any(v != v for v in values):
        raise RuntimeError("reranker returned invalid scores")
    return values


def order(query: str, texts: list[str]) -> list[int]:
    """Positions of texts, best first."""
    values = scores(query, texts)
    return sorted(range(len(values)), key=lambda i: (-values[i], i))
