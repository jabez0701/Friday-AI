# Friday — Personal AI Second Brain

> A voice-first AI assistant that lives inside your Obsidian vault.  
> Ask questions, get context-aware answers drawn from your own notes, and interact entirely by voice or chat.

<!-- Add a screenshot here: screenshots/friday-ui.png -->

---

## What is this?

Friday is a local-first AI assistant built on top of an [Obsidian](https://obsidian.md/) vault. It combines semantic search over your personal notes with a large language model of your choice, a neural voice pipeline, and a polished web UI — all running on your own machine with a single command.

**Core capabilities:**
- Semantic search over your Obsidian vault using MiniLM + FAISS
- LLM routing: Local (LM Studio), API (OpenAI / Groq / HuggingFace), or Auto
- Streaming chat responses (SSE) with live token display
- Neural TTS via Microsoft Edge (Aria voice) with offline pyttsx3 fallback
- Voice input via faster-whisper (local, no cloud STT)
- Session-aware context building with learning tracker
- Runtime vault switching, mid-session provider switching
- Glassmorphism UI with Forest Mist colour theme

---

## Project Structure

```
Second_Brain/
├── brain/
│   ├── chat.py              # SecondBrainSession — context builder + turn manager
│   ├── llm_router.py        # LLM routing: Local / API / Auto + SSE streaming
│   ├── semantic_search.py   # MiniLM + FAISS singleton search engine
│   ├── voice.py             # TTS (edge-tts + pyttsx3 fallback)
│   ├── learning_tracker.py  # Topic exposure + stagnation detection
│   └── web_search.py        # Optional Tavily web search integration
│
├── mcp_server/
│   ├── server.py            # FastAPI server — all routes, startup, SSE
│   ├── vault_reader.py      # Obsidian vault reader + path normalisation
│   └── config.py            # Runtime config store
│
├── web/
│   └── friday/
│       ├── index.html       # Main UI
│       ├── app.js           # All UI logic (voice, chat, streaming, settings)
│       └── style.css        # Forest Mist glassmorphism theme
│
├── prompts/                 # System prompt templates
├── tests/                   # Test scripts
├── requirements.txt
├── ROADMAP.md
└── RUN_DEMO.md
```

---

## Requirements

| Requirement | Version / Notes |
|---|---|
| Python | 3.10 or 3.11 recommended |
| ffmpeg | Required for audio conversion (pydub) |
| LM Studio *(optional)* | For local LLM inference |
| Obsidian vault | Any existing vault folder on your machine |
| Internet | Only needed for API mode (OpenAI/Groq) and Edge TTS |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/jabez0701/Friday-second-brain.git
cd Friday-second-brain
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `faster-whisper` will download its speech model (~74 MB for "base") automatically on first use.

### 4. Install ffmpeg

ffmpeg is required for audio format conversion (mp3 → wav for TTS playback).

- **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add the `bin/` folder to your system PATH.
- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt install ffmpeg`

Verify with: `ffmpeg -version`

### 5. Set up environment variables *(API mode only)*

Create a `.env` file in the project root if you plan to use API providers:

```env
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
HF_API_KEY=hf_...
TAVILY_API_KEY=tvly-...   # optional — only needed for web search
```

> **Local mode** (LM Studio) requires no API keys.

---

## Running Friday

### Start the server

```bash
venv\Scripts\python.exe -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000
```

Or on macOS/Linux:

```bash
venv/bin/python -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000
```

### Open the UI

Navigate to:

```
http://127.0.0.1:8000
```

That's it — Friday loads, warms up the semantic index, and is ready to talk.

---

## First-Time Setup (in the UI)

1. **Select your brain mode** — choose **Local** (LM Studio) or **API** (OpenAI/Groq) on the brain gate screen.
2. **Point to your vault** — open ⚙ Settings → Vault Path → enter your Obsidian vault directory (e.g. `C:\Users\you\Documents\MyVault`). Friday will index it automatically.
3. **Start chatting or speaking** — click the microphone button to speak, or type in the chat composer.

---

## LLM Modes

| Mode | What it does |
|---|---|
| **Local** | Routes all requests to LM Studio running on `localhost:1234`. No internet needed. |
| **API** | Uses OpenAI, Groq, or HuggingFace Inference API. Requires API key. |
| **Auto** | Tries Local first; falls back to API if LM Studio is unavailable. |

To switch mid-session: open ⚙ Settings → Provider.

---

## Voice Pipeline

**Speech-to-Text:** faster-whisper (runs fully local, "base" model by default)  
**Text-to-Speech:** Microsoft Edge neural voices (Aria, en-US) via `edge-tts` — requires internet. Falls back to `pyttsx3` offline voice if Edge TTS is unavailable.

---

## Semantic Search

Friday indexes your entire Obsidian vault on startup using `sentence-transformers` (MiniLM-L6-v2) and FAISS. The index is held in memory — queries are fast (< 50 ms on CPU for most vaults).

To force a re-index after adding notes: open ⚙ Settings → Rebuild Index.

---

## Troubleshooting

**Orb doesn't appear centred**  
Resize the browser window slightly — the canvas auto-fits.

**Edge TTS not working**  
You're offline. Friday automatically falls back to pyttsx3 (robotic voice). Check your internet connection for full neural voice quality.

**LM Studio not detected**  
Make sure LM Studio is running and a model is loaded before starting Friday. The health check hits `localhost:1234/v1/models`.

**Vault not indexing**  
Ensure the vault path uses forward slashes or is a raw Windows path. Paths with spaces are supported. Check the server terminal for index errors.

**`faster-whisper` model not downloading**  
You need internet on first run. The model caches to `~/.cache/huggingface/` after that.

---

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full plan. Upcoming highlights:

- **v0.7** — First MCP automation scenes (research → summarise → save note, daily briefing from vault, voice → multi-step workflow)
- **v0.4** — Hosted frontend demo / public deployment prep

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Semantic Search | sentence-transformers (MiniLM-L6-v2) + FAISS |
| LLM | LM Studio / OpenAI / Groq (configurable) |
| STT | faster-whisper |
| TTS | edge-tts (Microsoft Aria) + pyttsx3 fallback |
| Frontend | Vanilla JS + CSS (no framework) |
| Vault | Obsidian markdown files |

---

## License

MIT — do whatever you want, attribution appreciated.
