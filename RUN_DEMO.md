# Friday — Demo Day Runbook

## Quick Start (one command)

```powershell
$env:SECOND_BRAIN_VAULT_PATH="C:\Users\sfs24\Documents\Obsidian Vault\VOID"
venv\Scripts\python.exe -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000
```

Then open: **http://127.0.0.1:8000/**

---

## Pre-Demo Checklist

- [ ] LM Studio is running with a model loaded (for Local mode)
- [ ] Vault path env var is set (or the default `config.py` path is correct)
- [ ] `brain/vector.index` exists — if not, run the index build below
- [ ] Microphone permission is allowed in the browser
- [ ] Browser is Chrome or Edge (best WebAudio + mic support)

---

## If the FAISS index is missing or stale

Start the server first, then in a second terminal:

```powershell
venv\Scripts\python.exe brain\semantic_search.py
```

This hits the running server's `/list_notes` and `/read_note` endpoints, builds
the FAISS index, and writes `brain/vector.index` + `brain/metadata.json`.

---

## LLM Routing Options

### Option A — Local (LM Studio)
Start LM Studio, load any GGUF model, then use **"Local"** on the brain gate.
No env vars needed beyond the vault path.

### Option B — Groq API (fastest cloud option, free tier available)
```powershell
$env:GROQ_API_KEY="gsk_..."
```
Then select **"API → Groq"** on the brain gate.
Recommended model: `llama-3.1-8b-instant` (default, very fast)

### Option C — OpenAI
```powershell
$env:OPENAI_API_KEY="sk-..."
```
Then select **"API → OpenAI"** on the brain gate.
Recommended model: `gpt-4o-mini` (default)

---

## Demo Script (suggested flow)

1. **Open** http://127.0.0.1:8000/ — show the brain gate
2. **Select Local or API** and connect — watch the orb appear
3. **Type a message** about a topic in your vault — show streaming tokens
4. **Click the Latest Reply card** — show the chat panel sliding up
5. **Tap the mic** — say a question, tap again to stop, watch transcription + response
6. **Click the brand dot** (top-left) to cycle themes (Forest → Teal → Void)
7. **Right-click the brand dot** to open the colour palette
8. **Open ⚙ Settings** — show LM Studio health check + vault path
9. **Switch provider mid-session** via Settings → Apply — demonstrate no reload needed

---

## Theme System

- **Click** the green dot (top-left) → cycles Forest Mist → Teal Night → Void
- **Right-click or long-press** → opens the 3-swatch colour palette
- Theme persists across page reloads via `localStorage`

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| "LLM is not available" | Check LM Studio is running and a model is loaded |
| No TTS audio | edge-tts needs internet; pyttsx3 is the offline fallback |
| Mic button disabled | speech_recognition not installed; install it via pip |
| Empty replies | Vault index may be missing — run `semantic_search.py` |
| Orb off-centre on load | Hard-refresh (Ctrl+Shift+R) to clear browser cache |
| `ModuleNotFoundError` | Run `venv\Scripts\python.exe -m pip install -r requirements.txt` |

---

## Whisper Model Config (optional)

Whisper downloads its model automatically on first use (~74 MB for "base").
Control it with env vars:

```powershell
# Model size: tiny | base (default) | small | medium | large
$env:SECOND_BRAIN_WHISPER_MODEL="base"

# Device: auto (default) | cpu | cuda
$env:SECOND_BRAIN_WHISPER_DEVICE="auto"

# Pin language (leave unset for auto-detect)
$env:SECOND_BRAIN_WHISPER_LANG="en"
```

| Model  | Size   | Speed (CPU) | Best for |
|--------|--------|-------------|----------|
| tiny   | ~39 MB | Very fast   | Quick demos, weak hardware |
| base   | ~74 MB | Fast        | Default — good balance |
| small  | ~244 MB| Moderate    | Better accuracy, still usable |
| medium | ~769 MB| Slow on CPU | GPU recommended |

---

## Dependency Install (if needed)

```powershell
venv\Scripts\python.exe -m pip install -U `
  fastapi uvicorn httpx requests `
  sentence-transformers faiss-cpu `
  faster-whisper `
  edge-tts pydub `
  speechrecognition `
  tavily-python
```

> `pyttsx3` and `pocketsphinx` are optional (offline TTS/ASR fallbacks).
> `tavily-python` is optional (web search fallback when no notes match).
> `faster-whisper` replaces Google STT — local, accurate, no internet needed.
