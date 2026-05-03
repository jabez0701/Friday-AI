# mcp_server/server.py
import importlib.util
import os
import re
import time
import uuid
import asyncio
import threading
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .vault_reader import list_notes, read_note
from brain.chat import SecondBrainSession
from brain.llm_router import _has_internet, public_llm_config, sanitize_llm_config
from brain.voice import transcribe_wav, tts_to_wav

app = FastAPI(title="Friday MCP Server")

BASE_DIR       = Path(__file__).resolve().parent.parent
FRIDAY_WEB_DIR = BASE_DIR / "web" / "friday"
GENERATED_DIR  = FRIDAY_WEB_DIR / "generated"


# ── Startup: warm up embedding model in background ───────────────────────────
# This loads MiniLM + FAISS index into memory once so the first user message
# doesn't pay the cold-start cost (~2-4s).

@app.on_event("startup")
async def startup_warmup():
    def _warm():
        # 1. Semantic search (MiniLM + FAISS)
        try:
            from brain.semantic_search import warm_up
            warm_up()
            print("✅ Semantic search engine warmed up")
        except Exception as e:
            print(f"⚠️  Semantic search warm-up failed (non-fatal): {e}")

        # 2. Kokoro TTS — pre-load so first voice response isn't slow
        try:
            from brain.voice import _get_kokoro_model
            model = _get_kokoro_model()
            if model is not None:
                print(f"✅ Kokoro TTS ready — voices: {model.get_voices()}")
            else:
                print("⚠️  Kokoro not available — using edge-tts fallback")
        except Exception as e:
            print(f"⚠️  Kokoro warm-up failed (non-fatal): {e}")

        # 3. Whisper STT — pre-load so first voice message isn't slow
        try:
            from brain.voice import _get_whisper_model
            model = _get_whisper_model()
            if model is not None:
                print("✅ Whisper STT model loaded")
            else:
                print("⚠️  Whisper not available — using speech_recognition fallback")
        except Exception as e:
            print(f"⚠️  Whisper warm-up failed (non-fatal): {e}")

        # 3. Clean old TTS audio files left from a previous session
        _cleanup_generated()
    threading.Thread(target=_warm, daemon=True).start()

# ── Session store ─────────────────────────────────────────────────────────────

_sessions:      dict = {}
_sessions_lock        = Lock()
_last_seen:     dict = {}


def _get_session(session_id: str) -> SecondBrainSession:
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = SecondBrainSession()
        _last_seen[session_id] = time.time()
        return _sessions[session_id]


def _cleanup_sessions(max_age_s: float = 3600.0):
    now = time.time()
    with _sessions_lock:
        expired = [sid for sid, ts in _last_seen.items() if (now - ts) > max_age_s]
        for sid in expired:
            _sessions.pop(sid, None)
            _last_seen.pop(sid, None)


def _cleanup_generated(max_age_s: float = 600.0):
    """Delete old TTS audio files so the generated/ folder doesn't fill up."""
    if not GENERATED_DIR.exists():
        return
    now = time.time()
    for f in GENERATED_DIR.iterdir():
        try:
            if f.is_file() and (now - f.stat().st_mtime) > max_age_s:
                f.unlink(missing_ok=True)
        except Exception:
            pass


def _session_payload(session_id: str, session: SecondBrainSession) -> dict:
    return {
        "session_id": session_id,
        "config": public_llm_config(session.llm_config),
    }


# ── Static mounts ─────────────────────────────────────────────────────────────

if FRIDAY_WEB_DIR.exists():
    app.mount("/friday", StaticFiles(directory=str(FRIDAY_WEB_DIR), html=True), name="friday")


# ── Pages ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def home():
    index_path = FRIDAY_WEB_DIR / "index.html"
    if not index_path.exists():
        return "<h3>Friday UI not found. Make sure web/friday/index.html exists.</h3>"
    return index_path.read_text(encoding="utf-8")


# ── /api/status ───────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    """
    Returns capability flags the frontend uses to decide which features to offer.
    """
    has_sr      = importlib.util.find_spec("speech_recognition") is not None
    has_ps      = importlib.util.find_spec("pocketsphinx")       is not None
    has_tts     = importlib.util.find_spec("pyttsx3")            is not None
    has_whisper = importlib.util.find_spec("faster_whisper")     is not None

    from brain.voice import _whisper_model
    whisper_loaded = _whisper_model is not None

    return {
        "internet":       _has_internet(),
        "voice_online":   has_sr or has_whisper,
        "voice_offline":  has_whisper or (has_sr and has_ps),
        "tts":            has_tts,
        "stt_engine":     "whisper" if has_whisper else ("google" if has_sr else "none"),
        "whisper_loaded": whisper_loaded,
        "providers":      ["openai", "groq", "hf"],
        "default_config": public_llm_config(),
    }


# ── /api/config ───────────────────────────────────────────────────────────────

@app.post("/api/config")
def api_config_set(payload: dict):
    """
    POST /api/config
    Body: { "session_id": "...", "config": { "mode": "local|api|auto",
                                              "provider": "openai|groq|hf",
                                              "api_key": "...",
                                              "model": "..." } }

    v0.2 brain-selector: validates the incoming config before applying it so
    the frontend gets a clear error instead of a silent wrong-mode start.
    """
    _cleanup_sessions()

    session_id = (payload.get("session_id") or "").strip() or str(uuid.uuid4())
    raw_config  = payload.get("config") or {}

    # --- Validate before applying ---
    mode     = str(raw_config.get("mode") or "local").strip().lower()
    provider = str(raw_config.get("provider") or "openai").strip().lower()
    api_key  = str(raw_config.get("api_key") or "").strip()

    if mode in ("api", "auto") and not api_key:
        # Check whether an env-var key is available as a fallback
        from brain.llm_router import PROVIDER_DEFAULTS
        env_key  = PROVIDER_DEFAULTS.get(provider, {}).get("env_key", "")
        fallback = os.getenv(env_key, "").strip() if env_key else ""
        if not fallback:
            raise HTTPException(
                status_code=422,
                detail=f"API key required for mode '{mode}' with provider '{provider}'. "
                       f"Enter a key or switch to Local mode.",
            )

    session = _get_session(session_id)
    session.set_llm_config(raw_config)

    return _session_payload(session_id, session)


@app.get("/api/config")
def api_config_get(session_id: str = ""):
    """GET /api/config?session_id=... — returns the public config for a session."""
    _cleanup_sessions()
    sid     = session_id.strip() or str(uuid.uuid4())
    session = _get_session(sid)
    return _session_payload(sid, session)


# ── /api/chat ─────────────────────────────────────────────────────────────────

@app.post("/api/chat")
def api_chat(payload: dict):
    """
    POST /api/chat
    Body: { "session_id": "...", "message": "...", "config": {...} (optional) }
    Returns: { "session_id", "response", "provider", "learning", "config" }
    """
    _cleanup_sessions()

    session_id = (payload.get("session_id") or "").strip() or str(uuid.uuid4())
    message    = (payload.get("message")    or "").strip()
    session    = _get_session(session_id)

    # Optionally update config inline with the message (brain-selector mid-session)
    if payload.get("config"):
        session.set_llm_config(payload["config"])

    if not message:
        return JSONResponse({
            "session_id": session_id,
            "response":   "",
            "learning":   "",
            "provider":   "none",
            "config":     public_llm_config(session.llm_config),
        })

    assistant_msg, learning_hint = session.process_user_message(message)

    return {
        "session_id": session_id,
        "response":   assistant_msg.get("content", ""),
        "provider":   assistant_msg.get("provider", "unknown"),
        "learning":   learning_hint or "",
        "config":     public_llm_config(session.llm_config),
    }


# ── /api/chat/stream ─────────────────────────────────────────────────────────────

# Sentence boundary pattern
_SENTENCE_END = re.compile(r'(?<=[.!?])(?:\s+|$)')

# Minimum words before we flush a TTS chunk.
# Keeps Kokoro generating full natural phrases rather than single words.
_TTS_MIN_WORDS = 12


def _split_into_chunks(text: str) -> list[str]:
    """
    Split text into TTS-friendly chunks.
    Each chunk is a natural sentence group of at least _TTS_MIN_WORDS words.
    Short sentences are merged with the next one so Kokoro generates
    full fluent phrases rather than choppy fragments.
    """
    # Split on sentence boundaries
    raw = [p.strip() for p in _SENTENCE_END.split(text) if p.strip()]
    if not raw:
        return []

    chunks = []
    buf = ""
    for sentence in raw:
        buf = (buf + " " + sentence).strip() if buf else sentence
        if len(buf.split()) >= _TTS_MIN_WORDS:
            chunks.append(buf)
            buf = ""

    # Don't leave a dangling buffer unless it has real content
    if buf and len(buf.split()) >= 3:
        chunks.append(buf)

    return chunks


@app.post("/api/chat/stream")
async def api_chat_stream(payload: dict):
    """
    Streaming version of /api/chat using Server-Sent Events.

    TTS is generated sentence-by-sentence in background threads as tokens
    arrive, so the first audio chunk is ready within ~3-5 seconds instead
    of waiting for the full response.

    SSE event format:
        data: {"token": "..."}
        data: {"token": "..."}   (repeated)
        data: {"tts_chunk": "/friday/generated/tts_abc123_0.wav", "index": 0}
        data: {"tts_chunk": "/friday/generated/tts_abc123_1.wav", "index": 1}
        data: {"done": true, "session_id": "...", "provider": "...",
               "learning": "...", "chunk_count": N, "config": {...}}
    """
    _cleanup_sessions()

    session_id = (payload.get("session_id") or "").strip() or str(uuid.uuid4())
    message    = (payload.get("message")    or "").strip()
    session    = _get_session(session_id)

    if payload.get("config"):
        session.set_llm_config(payload["config"])

    if not message:
        async def _empty():
            yield f'data: {{"done": true, "session_id": "{session_id}", "chunk_count": 0}}\n\n'
        return StreamingResponse(_empty(), media_type="text/event-stream")

    async def _stream():
        import json as _json
        import queue as _queue
        from brain.llm_router import chat_completion_stream

        loop = asyncio.get_event_loop()

        # --- context retrieval ---
        context_block, learning_hint = await loop.run_in_executor(
            None, session.build_context, message
        )

        full_response = ""
        provider      = "unknown"

        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        tts_prefix   = uuid.uuid4().hex
        chunk_index  = 0
        sentence_buf = ""

        # Single worker queue — Kokoro is not safe for concurrent calls.
        # Sentences are queued here; one worker thread processes them in order.
        # Each processed chunk fires an SSE event back via sse_queue.
        work_q: _queue.Queue = _queue.Queue()   # items: (idx, text) | None
        sse_queue: asyncio.Queue = asyncio.Queue()

        def _tts_worker():
            """Single background thread that processes TTS work items in order."""
            while True:
                item = work_q.get()
                if item is None:          # poison pill — shutdown
                    work_q.task_done()
                    # Signal completion
                    loop.call_soon_threadsafe(sse_queue.put_nowait, "__tts_done__")
                    break

                idx, text = item
                try:
                    out_path = GENERATED_DIR / f"tts_{tts_prefix}_{idx}.wav"
                    actual   = tts_to_wav(text, out_path)
                    url      = f"/friday/generated/{Path(actual).name}"
                    loop.call_soon_threadsafe(
                        sse_queue.put_nowait,
                        _json.dumps({"tts_chunk": url, "index": idx}),
                    )
                except Exception as exc:
                    logger.warning("TTS chunk %d failed: %s", idx, exc)
                finally:
                    work_q.task_done()

        # Start the single worker thread
        worker = threading.Thread(target=_tts_worker, daemon=True)
        worker.start()

        def _enqueue_sentence(text: str):
            nonlocal chunk_index
            text = text.strip()
            if len(text) < 4:
                return
            work_q.put((chunk_index, text))
            chunk_index += 1

        def _maybe_flush(buf: str, final: bool = False) -> str:
            """
            Scan buf for sentence boundaries. Flush complete groups of
            _TTS_MIN_WORDS words to the TTS worker. Return the unflushed tail.
            Uses character-position tracking to avoid string-search bugs.
            """
            if not buf.strip():
                return buf

            # Find all sentence-end positions in buf
            boundaries = [m.end() for m in _SENTENCE_END.finditer(buf)]

            if not boundaries:
                # No sentence end found yet
                if final and len(buf.split()) >= 3:
                    _enqueue_sentence(buf)
                    return ""
                return buf

            # Walk boundaries, accumulating words until we hit _TTS_MIN_WORDS
            last_flushed_pos = 0
            pending_start    = 0
            pending_words    = 0

            for pos in boundaries:
                segment       = buf[pending_start:pos].strip()
                segment_words = len(segment.split()) if segment else 0
                pending_words += segment_words

                if pending_words >= _TTS_MIN_WORDS:
                    chunk = buf[last_flushed_pos:pos].strip()
                    if chunk:
                        _enqueue_sentence(chunk)
                    last_flushed_pos = pos
                    pending_start    = pos
                    pending_words    = 0

            remainder = buf[last_flushed_pos:].strip()

            if final and remainder and len(remainder.split()) >= 3:
                _enqueue_sentence(remainder)
                return ""

            return remainder

        # --- stream tokens ---
        try:
            async for token, prov in chat_completion_stream(
                session.build_messages(message, context_block),
                config=session.llm_config,
            ):
                provider      = prov
                full_response += token
                sentence_buf  += token
                yield f"data: {_json.dumps({'token': token})}\n\n"

                sentence_buf = _maybe_flush(sentence_buf)

                # Drain any ready TTS chunks
                while not sse_queue.empty():
                    event = sse_queue.get_nowait()
                    if event != "__tts_done__":
                        yield f"data: {event}\n\n"

        except Exception as exc:
            yield f"data: {_json.dumps({'error': str(exc)})}\n\n"
            full_response = "LLM is not available. Start the local model server or configure an API key."
            provider = "none"

        # Flush remaining fragment then send poison pill
        _maybe_flush(sentence_buf, final=True)
        work_q.put(None)  # tell worker to stop after finishing queue

        # --- save turn ---
        session.commit_turn(message, full_response)

        # --- drain TTS events until worker signals done ---
        deadline = loop.time() + 120.0   # 2 min max
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                event = await asyncio.wait_for(sse_queue.get(), timeout=min(remaining, 1.0))
                if event == "__tts_done__":
                    break
                yield f"data: {event}\n\n"
            except asyncio.TimeoutError:
                if not worker.is_alive():
                    break

        done_payload = {
            "done":        True,
            "session_id":  session_id,
            "response":    full_response,
            "provider":    provider,
            "learning":    learning_hint or "",
            "chunk_count": chunk_index,
            "config":      public_llm_config(session.llm_config),
        }
        yield f"data: {_json.dumps(done_payload)}\n\n"

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


# ── /api/transcribe ───────────────────────────────────────────────────────────

@app.post("/api/transcribe")
async def api_transcribe(audio: UploadFile = File(...)):
    """
    Accept any audio format and transcribe it.
    Converts to WAV first using pydub (requires ffmpeg) for maximum
    compatibility with faster-whisper on Windows.
    Falls back to passing the raw file if pydub/ffmpeg is unavailable.
    """
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    original_suffix = Path(audio.filename or "audio.webm").suffix.lower() or ".webm"
    tmp_path = GENERATED_DIR / f"mic_{uuid.uuid4().hex}{original_suffix}"
    wav_path = tmp_path.with_suffix(".wav")

    raw = await audio.read()
    if not raw:
        return {"text": ""}
    tmp_path.write_bytes(raw)

    transcribe_path = tmp_path
    converted = False

    # Try to convert to WAV for best whisper compatibility on Windows
    if original_suffix != ".wav":
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_file(str(tmp_path))
            seg.export(str(wav_path), format="wav")
            transcribe_path = wav_path
            converted = True
        except Exception:
            # pydub/ffmpeg not available — pass raw file and hope whisper handles it
            pass

    try:
        text = transcribe_wav(transcribe_path, prefer_online=_has_internet())
    finally:
        tmp_path.unlink(missing_ok=True)
        if converted:
            wav_path.unlink(missing_ok=True)

    return {"text": text}


# ── /api/tts ──────────────────────────────────────────────────────────────────

@app.post("/api/tts")
def api_tts(payload: dict):
    text = (payload.get("text") or "").strip()
    if not text:
        return {"url": ""}

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"tts_{uuid.uuid4().hex}.wav"
    out_path = GENERATED_DIR / out_name

    try:
        actual_path = tts_to_wav(text, out_path)
        # actual_path may be .mp3 if wav conversion was unavailable
        actual_name = Path(actual_path).name
        return {"url": f"/friday/generated/{actual_name}"}
    except Exception:
        return {"url": ""}


# ── Vault endpoints (used by brain/semantic_search.py) ────────────────────────

@app.get("/list_notes")
def api_list_notes():
    return list_notes()


@app.get("/read_note")
def api_read_note(path: str):
    try:
        return read_note(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── /api/vault/set ──────────────────────────────────────────────────────────────

@app.post("/api/vault/set")
def api_vault_set(payload: dict):
    """
    POST /api/vault/set
    Body: { "path": "C:/Users/.../Obsidian Vault/VOID" }
    Updates the vault path at runtime for the current server process.
    Also rebuilds the FAISS index so new notes are immediately searchable.
    """
    import mcp_server.config as cfg
    from brain.semantic_search import build_index

    raw_path = (payload.get("path") or "").strip()
    if not raw_path:
        raise HTTPException(status_code=422, detail="path is required")

    new_path = Path(raw_path)
    if not new_path.exists() or not new_path.is_dir():
        raise HTTPException(
            status_code=422,
            detail=f"Directory not found: {raw_path}"
        )

    # Update at runtime — affects all subsequent list_notes / read_note calls
    cfg.VAULT_PATH = new_path

    # Re-import vault_reader so it picks up the new VAULT_PATH
    import importlib
    import mcp_server.vault_reader as vr
    importlib.reload(vr)

    # Rebuild the search index in a background thread
    def _rebuild():
        try:
            notes = vr.list_notes()
            full = []
            for n in notes:
                try:
                    full.append(vr.read_note(n["path"]))
                except Exception:
                    pass
            if full:
                build_index(full)
                print(f"✅ Vault index rebuilt: {len(full)} notes from {new_path}")
        except Exception as e:
            print(f"⚠️  Index rebuild failed: {e}")

    threading.Thread(target=_rebuild, daemon=True).start()

    return {
        "path": str(new_path),
        "note_count": len(vr.list_notes()),
        "status": "rebuilding_index",
    }


@app.get("/api/vault/info")
def api_vault_info():
    """Returns the current vault path and note count."""
    import mcp_server.config as cfg
    try:
        notes = list_notes()
        return {
            "path": str(cfg.VAULT_PATH),
            "note_count": len(notes),
            "exists": cfg.VAULT_PATH.exists(),
        }
    except Exception as exc:
        return {"path": str(cfg.VAULT_PATH), "note_count": 0, "exists": False}


# ── /api/lm/health ─────────────────────────────────────────────────────────────

@app.get("/api/lm/health")
def api_lm_health():
    """
    Checks whether LM Studio is reachable at the configured local URL.
    Returns { up: bool, url: str, latency_ms: int | null }
    """
    import requests as _req
    import time as _time
    from brain.llm_router import PROVIDER_DEFAULTS

    local_url = PROVIDER_DEFAULTS.get("local", {}).get("url", "http://localhost:1234/v1/chat/completions")
    # Use the models endpoint instead of chat — faster and doesn't cost a generation
    models_url = local_url.replace("/chat/completions", "/models")

    t0 = _time.monotonic()
    try:
        r = _req.get(models_url, timeout=3)
        latency = int((_time.monotonic() - t0) * 1000)
        up = r.status_code < 500
    except Exception:
        up = False
        latency = None

    return {"up": up, "url": models_url, "latency_ms": latency}


# ── /api/write/stream ──────────────────────────────────────────────────────────

@app.post("/api/write/stream")
async def api_write_stream(payload: dict):
    """
    Streaming write / autocomplete endpoint.
    Unlike /api/chat/stream this endpoint:
      - Uses a write-focused system prompt (no conversational filler)
      - Skips vault context retrieval entirely (faster, cleaner output)
      - Does NOT generate TTS
      - Accepts an optional 'context' field (existing text for autocomplete)

    Modes:
      write        — generate from a prompt description
      autocomplete — complete text given a partial draft in 'context'
    """
    session_id = (payload.get("session_id") or "").strip() or str(uuid.uuid4())
    prompt     = (payload.get("prompt")    or "").strip()
    context    = (payload.get("context")   or "").strip()
    mode       = (payload.get("mode")      or "write").strip().lower()
    session    = _get_session(session_id)

    if not prompt and not context:
        async def _empty():
            yield 'data: {"done": true}\n\n'
        return StreamingResponse(_empty(), media_type="text/event-stream")

    WRITE_SYSTEM = (
        "You are a precise writing assistant. "
        "Output only the requested content — no preamble, no explanation, no meta-commentary. "
        "Do not start with phrases like 'Sure!', 'Here is', 'Certainly', or similar. "
        "Write clean, well-structured prose or code as requested. "
        "Use markdown formatting where appropriate (headers, code blocks, lists). "
        "Stop cleanly at the end of the content — do not add summaries or closing remarks."
    )

    AUTOCOMPLETE_SYSTEM = (
        "You are a writing autocomplete engine. "
        "The user has provided a partial draft. Continue it naturally. "
        "Match the existing tone, style, and subject exactly. "
        "Output ONLY the continuation — do not repeat what has already been written. "
        "Do not add any preamble, explanation, or closing remarks. "
        "Stop when the thought or section is naturally complete."
    )

    if mode == "autocomplete":
        system_msg = AUTOCOMPLETE_SYSTEM
        user_msg   = f"Continue this text:\n\n{context}"
        if prompt:
            user_msg += f"\n\nAdditional instruction: {prompt}"
    else:
        system_msg = WRITE_SYSTEM
        user_msg   = prompt
        if context:
            user_msg += f"\n\nExisting content to build on:\n{context}"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": user_msg},
    ]

    async def _stream():
        import json as _json
        from brain.llm_router import chat_completion_stream

        full_response = ""
        provider      = "unknown"

        try:
            async for token, prov in chat_completion_stream(
                messages,
                temperature=0.5,
                config=session.llm_config
            ):
                provider      = prov
                full_response += token
                yield f"data: {_json.dumps({'token': token})}\n\n"

        except Exception as exc:
            yield f"data: {_json.dumps({'error': str(exc)})}\n\n"

        yield f"data: {_json.dumps({'done': True, 'session_id': session_id, 'provider': provider})}\n\n"

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── /api/vault/save ───────────────────────────────────────────────────────────────

@app.post("/api/vault/save")
def api_vault_save(payload: dict):
    """
    POST /api/vault/save
    Body: { "filename": "my-note.md", "content": "# My Note\n..." }
    Saves directly into the Obsidian vault root.
    Filename is sanitised — path traversal is not allowed.
    """
    import mcp_server.config as cfg
    import re

    raw_filename = (payload.get("filename") or "").strip()
    content      = payload.get("content") or ""

    if not raw_filename:
        raise HTTPException(status_code=422, detail="filename is required")

    safe_name = re.sub(r'[\\/:*?"<>|]', "-", raw_filename).lstrip(". ")
    if not safe_name:
        raise HTTPException(status_code=422, detail="Invalid filename")
    if not safe_name.endswith(".md"):
        safe_name += ".md"

    vault_path = cfg.VAULT_PATH
    if not vault_path.exists():
        raise HTTPException(status_code=503, detail="Vault path not found")

    out_path = vault_path / safe_name
    out_path.write_text(content, encoding="utf-8")
    return {"path": str(out_path), "filename": safe_name}
