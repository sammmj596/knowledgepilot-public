import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INGEST_DATA_DIR = os.environ.get("INGEST_DATA_DIR", str(BASE_DIR / "data" / "files"))

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "production_rag_docs")
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.environ.get("RAG_RETRIEVAL_K", "4"))
RETRIEVAL_MODE = os.environ.get("RAG_RETRIEVAL_MODE", "hybrid")
if RETRIEVAL_MODE not in {"hybrid", "dense"}:
    raise ValueError("RAG_RETRIEVAL_MODE must be hybrid or dense")
# Optional reranking and planner switches. Both are off by default, which keeps the previous behaviour.
RERANK_ENABLED = os.environ.get("RAG_RERANK", "0")
SKIP_PLANNER = os.environ.get("RAG_SKIP_PLANNER", "0")
for _name, _value in (("RAG_RERANK", RERANK_ENABLED), ("RAG_SKIP_PLANNER", SKIP_PLANNER)):
    if _value not in {"0", "1"}:
        raise ValueError(f"{_name} must be 0 or 1")
RERANK_ENABLED = RERANK_ENABLED == "1"
SKIP_PLANNER = SKIP_PLANNER == "1"
RERANK_POOL = int(os.environ.get("RAG_RERANK_POOL", "20"))
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_REVISION = os.environ.get("RAG_RERANK_REVISION", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")
# "rule" calls the planner only for questions that match app/planner_gate.py; "off" runs the planner on every question.
PLANNER_GATE = os.environ.get("RAG_PLANNER_GATE", "rule")
if PLANNER_GATE not in {"rule", "off"}:
    raise ValueError("RAG_PLANNER_GATE must be rule or off")
RAG_MAX_RETRIES = int(os.environ.get("RAG_MAX_RETRIES", "2"))
SUB_QUESTION_WORKERS = int(os.environ.get("RAG_SUB_QUESTION_WORKERS", "6"))
MAX_SUB_QUESTIONS = int(os.environ.get("RAG_MAX_SUB_QUESTIONS", "4"))

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
MCP_ENABLED_TOOLS = os.environ.get("MCP_ENABLED_TOOLS", "tavily_search")

MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "13306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "rag")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

OPENSEARCH_URL = os.environ.get("OPENSEARCH_URL", "")
OPENSEARCH_USER = os.environ.get("OPENSEARCH_USER", "")
OPENSEARCH_PASSWORD = os.environ.get("OPENSEARCH_PASSWORD", "")

# Optional benchmark controls; absent values preserve application defaults.
EVAL_CACHE_NAMESPACE = os.environ.get("RAG_EVAL_CACHE_NAMESPACE", "")
if EVAL_CACHE_NAMESPACE:
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", EVAL_CACHE_NAMESPACE):
        raise ValueError("Invalid evaluation cache namespace")
EVAL_BYPASS_CACHES = os.environ.get("RAG_EVAL_BYPASS_CACHES", "0")
if EVAL_BYPASS_CACHES not in {"0", "1"}:
    raise ValueError("RAG_EVAL_BYPASS_CACHES must be 0 or 1")
EVAL_BYPASS_CACHES = EVAL_BYPASS_CACHES == "1"
