# Friday Roadmap

## Vision

Friday becomes a voice-first personal assistant with two strong product paths:

1. A polished assistant UI that feels premium immediately.
2. An MCP-powered automation layer that turns Friday into a real workflow engine.

The project stays lightweight and local-first where possible, while also supporting
bring-your-own API usage when convenience matters more than full local privacy.

---

## Product Principles

- Voice-first, text-capable
- Offline-first by default
- Bring-your-own-model support
- MCP as the long-term differentiator
- Hosted frontend where it helps, optional local bridge where it is required

---

## Milestones

### v0.1 — Friday Core Experience ✅
Goal: make Friday feel distinct and usable as a daily assistant.
- Premium black-and-violet UI
- Voice mode and text mode
- Listening, thinking, and speaking visual states
- Spoken responses with female-preferred voice
- Stable local server flow

---

### v0.2 — Brain Selection ✅
Goal: let users choose how Friday thinks before chatting.
- Startup selector screen: "Choose your brain"
- Local mode routed to LM Studio
- API mode routed to user-selected provider (OpenAI, Groq, HF)
- Runtime in-memory config object
- No API key persistence to disk
- Per-session API key entry, server-side validation

---

### v0.3 — UI Redesign + Voice Pipeline Upgrade ✅
Goal: make Friday feel polished and the voice pipeline accurate.

**UI (Steps 1–4 complete)**
- Step 1 — Hollow orb visualizer with 140 radial audio-reactive spokes
- Step 2 — Glassmorphism panels (topbar, chat, composer, settings, brain gate)
- Step 3 — Forest Mist colour palette; no neon glows rule established
- Step 4 — Theme system: Forest Mist / Teal Night / Void
  - Click brand dot to cycle; right-click for palette picker
  - localStorage persistence

**UI (Steps 5–6 — planned)**
- Step 5 — Background image picker (File System Access API, blur slider)
- Step 6 — Niche features: voice picker, dark/light mode toggle

**Voice pipeline**
- faster-whisper integration (replaces Google STT — local, accurate, offline)
  - Auto device detection (CPU / CUDA)
  - Built-in VAD filter on transcription (trims silence, prevents hallucination)
  - Lazy singleton load; unload_whisper() for memory reclaim
- TTS asyncio fix — coroutine-was-never-awaited warning eliminated
- edge-tts → pyttsx3 fallback chain unchanged

---

### v0.4 — Specialist Model Routing (Planned)
Goal: route coding and architecture tasks to specialist local models instead of
the general conversation model, making Friday genuinely useful for dev work.

**Background**
LM Studio supports multi-model serving (v0.3.5+). Two specialist models are
available locally:
- DeepSeek Coder 6.7B Q4_K_S   — code generation, debugging, explanation
- DeepSeek R1 8B Instruct Q4_K_M — reasoning, planning, architecture design

**What gets built**
- `brain/specialist_router.py`
  - `detect_intent(message)` → "code" | "reason" | "general"
    Fast local detection: regex + keyword signals, zero LLM calls
  - Code signals: write/implement/debug/function/class/script/SQL/regex +
    any code fences in the message
  - Reasoning signals: design/plan/architect/structure/compare/trade-off/
    "how would you build"/"steps to"
  - `call_specialist(messages, intent, config)` → streams tokens from the
    right model; silent fallback to main model if specialist not loaded
  - Specialist-specific system prompts injected per intent type

- `mcp_server/server.py`
  - `/api/lm/models` endpoint — queries LM Studio's `/v1/models`, returns
    which models are currently loaded (used by UI and routing logic)

- `web/friday/app.js`
  - Model pill shows specialist name when routing kicks in
    (e.g. "DeepSeek Coder" instead of main model name)

**Hardware requirement**
Lenovo LOQ i5-13HX, 24 GB DDR5, RTX 3050 6 GB VRAM.
See hardware analysis section below before implementing.

**Status:** Planned — pending hardware discussion and ordering decision
(see: Write/Autocomplete vs Specialist Routing below)

---

### v0.5 — Write & Autocomplete Mode (Planned)
Goal: give Friday the ability to write and complete text directly in the UI,
making it useful as a writing assistant alongside a voice assistant.

**What this means**
- A "Write" mode in the composer: user types a prompt or partial text,
  Friday completes/expands it inline with streaming output
- Autocomplete trigger: configurable hotkey (e.g. Tab or Ctrl+Space) while
  typing in the composer
- Output goes into an editable text area, not the chat bubble — user can
  refine before accepting
- Can use the general model or be routed to a specialist (DeepSeek Coder
  for code completions specifically)

**Status:** Planned — see ordering discussion below

---

### v0.6 — MCP Showcase Layer (Planned)
Goal: turn Friday into an automation demo platform.
- MCP tool integrations in focused groups
- High-visibility workflows over random tool count
- Friday performs multi-step actions, not just replies

Suggested MCP tool groups:
- Knowledge and note tools (read/write Obsidian vault)
- Web research tools (Tavily search + summarise)
- Local file/system tools
- Productivity tools
- Dev/repo tools

First automation scenes:
1. Research a topic → summarise → save note to vault
2. Compare vault knowledge with web context → refine note
3. Voice request → multi-step workflow
4. Daily briefing from notes and tasks

**Status:** Planned

---

### v1.0 — Friday as an Automation Assistant (Planned)
Goal: combine strong UX, flexible LLM choice, and visible automation.
- Smooth onboarding
- Local or API model freedom
- Optional hosted frontend
- Optional local bridge
- MCP-powered workflows that are demo-worthy and practical

---

## Feature Ordering Discussion

### v0.4 Specialist Routing vs v0.5 Write/Autocomplete — which first?

**Arguments for Specialist Routing first:**
- The infrastructure (multi-model routing, intent detection) is a foundation
  that Write/Autocomplete can also use later
- More dramatic demo — Friday visibly switching models based on what you ask
- DeepSeek Coder specifically is very strong at code gen; general models are not

**Arguments for Write/Autocomplete first:**
- No hardware risk — uses the single model already loaded
- Immediately useful for daily work regardless of what model is running
- Simpler to build — UI change + prompt engineering, no routing layer needed
- The routing layer becomes more powerful once write mode exists as a target

**Current leaning:** Write/Autocomplete (v0.5) before Specialist Routing (v0.4)
because it has zero hardware risk and delivers immediate daily value.
Specialist routing becomes the upgrade on top.

---

## Hardware Analysis — Running 3 Models Simultaneously

**System:** Lenovo LOQ, Intel i5-13500HX, 24 GB DDR5, RTX 3050 6 GB VRAM

### Model memory requirements (Q4_K quantisation)

| Model                        | VRAM (GPU layers) | RAM (CPU fallback) |
|------------------------------|-------------------|--------------------|
| Main conversation model ~7B  | ~4.5 GB           | ~5.5 GB            |
| DeepSeek Coder 6.7B Q4_K_S   | ~4.2 GB           | ~5.0 GB            |
| DeepSeek R1 8B Q4_K_M        | ~5.2 GB           | ~6.0 GB            |
| faster-whisper base           | ~0.3 GB           | ~0.3 GB            |
| MiniLM (semantic search)      | ~0.1 GB           | ~0.2 GB            |

### The VRAM constraint (6 GB)

**Running all 3 LLMs on GPU simultaneously: not possible.**
6 GB VRAM cannot hold even two 7B models at Q4. Each one needs ~4–5 GB alone.

**LM Studio's multi-model mode** loads models into VRAM as they are called and
can offload layers to RAM when VRAM is full — but with 6 GB this means heavy
layer-splitting, which significantly increases latency (2–5× slower per token).

### What actually works on this hardware

**Option A — Single GPU model at a time (recommended)**
Load one LLM into VRAM at a time. Specialist routing works by having LM Studio
swap the active model when a specialist is needed. Swap time: ~5–15 seconds.
Acceptable for non-realtime tasks (write code, plan architecture) but too slow
for mid-conversation switching.

**Option B — One model on GPU, one on CPU**
Main model on GPU (~4.5 GB VRAM, fast).
DeepSeek Coder on CPU only (~5 GB RAM, slow — ~3–8 tok/s on i5-13HX).
R1 not loaded unless explicitly requested.
This works but the CPU model will feel noticeably slower.

**Option C — CPU-only for specialists, GPU for conversation (best balance)**
- Friday's conversation model: GPU (fast, responsive)
- DeepSeek Coder: CPU, called only when a code task is detected
- R1: CPU, called only for explicit reasoning/planning requests
- Whisper base: CPU (already fast enough, ~0.3 GB)
- MiniLM: CPU (tiny, already running this way)

24 GB DDR5 RAM comfortably fits all models in RAM simultaneously.
The i5-13500HX has strong single-thread performance for CPU inference.
DeepSeek Coder at CPU-only will be ~3–6 tok/s — usable for code gen
(you're reading it anyway, not listening to it spoken).

### Recommendation

**Implement Option C.** Configure LM Studio to:
- Keep the main conversation model GPU-accelerated
- Load DeepSeek Coder and R1 with 0 GPU layers (CPU-only)

This way all three can be resident in RAM simultaneously with no swapping,
conversation stays fast, and specialists work for tasks where a few seconds
per token is acceptable (writing code, planning architecture).

---

## Key Rules (Ongoing)

- No neon glows — soft diffused only
- Niche features (voice picker, dark/light mode) deferred until core is done
- One server command:
  `venv\Scripts\python.exe -m uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000`
- Specialist models: CPU-only in LM Studio (0 GPU layers) to coexist with
  the main conversation model on the RTX 3050 6 GB
