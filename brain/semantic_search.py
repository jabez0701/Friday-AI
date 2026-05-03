import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json
import os
import threading

# ---------------- CONFIG ----------------

BASE_DIR       = Path(__file__).resolve().parent
MODEL_NAME     = "all-MiniLM-L6-v2"
INDEX_FILE     = BASE_DIR / "vector.index"
METADATA_FILE  = BASE_DIR / "metadata.json"


# ── Singleton search engine ───────────────────────────────────────────────────
# Loaded once at import time (or first use) and kept in memory for the
# lifetime of the server process. Re-loading from disk on every query
# was the biggest single latency contributor (~2-4s per message).

class _SearchEngine:
    def __init__(self):
        self._lock    = threading.Lock()
        self._index   = None
        self._meta    = None
        self._model   = None
        self._ready   = False

    def _load(self):
        """Load index, metadata, and model into memory. Called once."""
        model_name = os.getenv("SECOND_BRAIN_EMBEDDING_MODEL", MODEL_NAME)
        self._model = SentenceTransformer(model_name)

        if INDEX_FILE.exists() and METADATA_FILE.exists():
            self._index = faiss.read_index(str(INDEX_FILE))
            with METADATA_FILE.open("r", encoding="utf-8") as f:
                self._meta = json.load(f)
        else:
            # No index yet — will be built on first call to build_index()
            self._index = None
            self._meta  = []

        self._ready = True

    def ensure_ready(self):
        """Idempotent — loads once, then returns immediately on subsequent calls."""
        if self._ready:
            return
        with self._lock:
            if not self._ready:   # double-checked locking
                self._load()

    def reload_index(self):
        """Called after build_index() to hot-swap the in-memory index."""
        with self._lock:
            if INDEX_FILE.exists():
                self._index = faiss.read_index(str(INDEX_FILE))
            if METADATA_FILE.exists():
                with METADATA_FILE.open("r", encoding="utf-8") as f:
                    self._meta = json.load(f)

    @property
    def model(self):
        self.ensure_ready()
        return self._model

    def search(self, query: str, top_k: int = 3):
        self.ensure_ready()
        if self._index is None or not self._meta:
            return []

        query_vec = self._model.encode([query])
        distances, indices = self._index.search(np.array(query_vec), top_k)
        return [self._meta[i]["path"] for i in indices[0] if 0 <= i < len(self._meta)]

    def search_with_scores(self, query: str, top_k: int = 3):
        """Like search() but returns (path, l2_distance) tuples.
        Lower distance = more similar. Callers can filter by threshold."""
        self.ensure_ready()
        if self._index is None or not self._meta:
            return []

        query_vec = self._model.encode([query])
        distances, indices = self._index.search(np.array(query_vec), top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self._meta):
                results.append((self._meta[idx]["path"], float(dist)))
        return results


_engine = _SearchEngine()


def get_model():
    """Backward-compatible accessor used by older callers."""
    return _engine.model


def warm_up():
    """
    Call this at server startup (in a background thread) so the first
    real query doesn't pay the cold-start cost.
    """
    _engine.ensure_ready()


# ---------------- BUILD INDEX ----------------

def build_index(notes):
    texts    = [n["content"] for n in notes]
    metadata = [{"path": n["path"]} for n in notes]

    model      = _engine.model          # reuse the already-loaded model
    embeddings = model.encode(texts, show_progress_bar=True)

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, str(INDEX_FILE))
    with METADATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(metadata, f)

    # Hot-swap the in-memory index so searches immediately use the new data
    _engine.reload_index()
    print("✅ Index built and hot-swapped into memory")


# ---------------- SEARCH ----------------

def search(query: str, top_k: int = 3):
    """Main entry point. Uses the in-memory singleton — no disk I/O."""
    return _engine.search(query, top_k)


def search_with_scores(query: str, top_k: int = 3):
    """Returns (path, l2_distance) tuples. Lower distance = more similar."""
    return _engine.search_with_scores(query, top_k)


# ----------------- Main (rebuild index) ------------------

if __name__ == "__main__":
    import requests

    MCP_BASE_URL = "http://127.0.0.1:8000"
    notes_list   = requests.get(f"{MCP_BASE_URL}/list_notes").json()
    full_notes   = []

    for note in notes_list:
        content = requests.get(
            f"{MCP_BASE_URL}/read_note",
            params={"path": note["path"]}
        ).json()
        full_notes.append(content)

    build_index(full_notes)
