"""
brain/voice.py
──────────────
Speech pipeline for Friday.

Transcription  : faster-whisper  (local, accurate, no internet needed)
                 Falls back to speech_recognition / Google if Whisper fails.

TTS (primary)  : Kokoro ONNX     (local, neural quality, fully offline)
TTS (fallback) : edge-tts        (Microsoft neural voice, needs internet)
TTS (last)     : pyttsx3         (offline, robotic, always works)

Kokoro model files must exist in the project root:
  kokoro-v0_19.onnx   (~310 MB)  model weights
  voices-v1.0.bin     (~27 MB)   voice embeddings

Download them from:
  https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0

espeak-ng must be installed on Windows for phoneme processing:
  https://github.com/espeak-ng/espeak-ng/releases/latest

Environment variables:
  SECOND_BRAIN_KOKORO_VOICE   voice name (default: af_sarah)
  SECOND_BRAIN_KOKORO_SPEED   speech speed 0.5-2.0 (default: 1.0)
  SECOND_BRAIN_KOKORO_MODEL   path to .onnx file (default: auto-detect)
  SECOND_BRAIN_KOKORO_VOICES  path to voices.bin  (default: auto-detect)
  SECOND_BRAIN_WHISPER_MODEL  faster-whisper model size (default: base)
  SECOND_BRAIN_WHISPER_DEVICE cpu | cuda | auto    (default: auto)
  SECOND_BRAIN_WHISPER_LANG   language code        (default: auto-detect)
  SECOND_BRAIN_TTS_VOICE      edge-tts voice name  (fallback only)

Good Kokoro voices (run get_kokoro_voices() to see all):
  af_sarah   American female, warm and expressive  ← default
  af_bella   American female, slightly brighter
  af_nicole  American female, smoother
  bf_emma    British female
  am_adam    American male
  bm_george  British male
"""

import asyncio
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ── Project root (where the .onnx and .bin files live) ───────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# Kokoro singleton
# ─────────────────────────────────────────────────────────────────────────────

_kokoro_model  = None
_kokoro_lock   = threading.Lock()
_kokoro_failed = False


def _find_model_file(env_var: str, default_names: list[str]) -> str | None:
    """Resolve a model file path from env var or by searching the project root."""
    env_val = os.getenv(env_var, "").strip()
    if env_val and Path(env_val).exists():
        return env_val

    for name in default_names:
        candidate = _PROJECT_ROOT / name
        if candidate.exists():
            return str(candidate)
    return None


def _get_kokoro_model():
    """
    Lazy-load the Kokoro ONNX model. Thread-safe; loads once.
    Returns None if model files are missing or Kokoro fails to initialise.
    """
    global _kokoro_model, _kokoro_failed

    if _kokoro_model is not None:
        return _kokoro_model
    if _kokoro_failed:
        return None

    with _kokoro_lock:
        if _kokoro_model is not None:
            return _kokoro_model
        if _kokoro_failed:
            return None

        try:
            from kokoro_onnx import Kokoro
            from kokoro_onnx.config import EspeakConfig

            model_path  = _find_model_file(
                "SECOND_BRAIN_KOKORO_MODEL",
                [
                    "kokoro-v1.0.int8.onnx",   # preferred: small, fast, same quality
                    "kokoro-v1.0.fp16.onnx",   # medium
                    "kokoro-v1.0.onnx",         # full f32
                    "kokoro-v0_19.int8.onnx",  # older quantized
                    "kokoro-v0_19.onnx",        # older f32
                ],
            )
            voices_path = _find_model_file(
                "SECOND_BRAIN_KOKORO_VOICES",
                ["voices-v1.0.bin", "voices.bin", "voices-v1.0.json", "voices.json"],
            )

            if not model_path:
                raise FileNotFoundError(
                    "kokoro-v0_19.onnx not found in project root. "
                    "Download from https://github.com/thewh1teagle/kokoro-onnx/releases"
                )
            if not voices_path:
                raise FileNotFoundError(
                    "voices-v1.0.bin not found in project root. "
                    "Download from https://github.com/thewh1teagle/kokoro-onnx/releases"
                )

            # Configure espeak-ng path for Windows
            espeak_cfg = None
            default_espeak = Path("C:/Program Files/eSpeak NG")
            if default_espeak.exists():
                espeak_cfg = EspeakConfig(
                    lib_path=str(default_espeak / "libespeak-ng.dll"),
                    data_path=str(default_espeak / "espeak-ng-data"),
                )
                logger.info("Using espeak-ng at %s", default_espeak)

            logger.info("Loading Kokoro TTS from %s …", model_path)
            _kokoro_model = Kokoro(
                model_path,
                voices_path,
                espeak_config=espeak_cfg,
            )
            logger.info(
                "Kokoro TTS ready. Available voices: %s",
                _kokoro_model.get_voices(),
            )
            return _kokoro_model

        except Exception as exc:
            logger.warning(
                "Kokoro TTS unavailable (%s) — will use edge-tts fallback.", exc
            )
            _kokoro_failed = True
            return None


def unload_kokoro():
    """Release Kokoro from memory. It will reload on next TTS call."""
    global _kokoro_model, _kokoro_failed
    with _kokoro_lock:
        _kokoro_model  = None
        _kokoro_failed = False


def get_kokoro_voices() -> list[str]:
    """Return list of available Kokoro voice names (loads model if needed)."""
    model = _get_kokoro_model()
    if model is None:
        return []
    return model.get_voices()


# ─────────────────────────────────────────────────────────────────────────────
# Whisper singleton
# ─────────────────────────────────────────────────────────────────────────────

_whisper_model  = None
_whisper_lock   = threading.Lock()
_whisper_failed = False


def _get_whisper_model():
    """
    Lazy-load the faster-whisper model. Thread-safe; loads once.
    Returns None if faster-whisper is not installed or the model fails to load.
    """
    global _whisper_model, _whisper_failed

    if _whisper_model is not None:
        return _whisper_model
    if _whisper_failed:
        return None

    with _whisper_lock:
        if _whisper_model is not None:
            return _whisper_model
        if _whisper_failed:
            return None

        try:
            from faster_whisper import WhisperModel

            model_size = os.getenv("SECOND_BRAIN_WHISPER_MODEL", "base").strip()
            device_env = os.getenv("SECOND_BRAIN_WHISPER_DEVICE", "auto").strip().lower()

            if device_env == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"
            else:
                device = device_env

            compute_type = "float16" if device == "cuda" else "int8"

            logger.info(
                "Loading faster-whisper '%s' on %s (%s) …",
                model_size, device, compute_type,
            )
            _whisper_model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
            logger.info("faster-whisper ready.")
            return _whisper_model

        except Exception as exc:
            logger.warning(
                "faster-whisper unavailable (%s) — will use fallback STT.", exc
            )
            _whisper_failed = True
            return None


def unload_whisper():
    """Release Whisper from memory. It will reload on next transcription call."""
    global _whisper_model, _whisper_failed
    with _whisper_lock:
        _whisper_model  = None
        _whisper_failed = False


# ─────────────────────────────────────────────────────────────────────────────
# Transcription
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_wav(path, prefer_online: bool = True) -> str:
    """
    Transcribe a WAV file to text.

    Priority:
      1. faster-whisper  (local, always tried first)
      2. speech_recognition / Google  (online fallback)
      3. speech_recognition / Sphinx  (offline last resort)
    """
    path = Path(path)

    # ── 1. faster-whisper ────────────────────────────────────────────────────
    model = _get_whisper_model()
    if model is not None:
        try:
            lang = os.getenv("SECOND_BRAIN_WHISPER_LANG", "").strip() or None
            segments, info = model.transcribe(
                str(path),
                language=lang,
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
            )
            transcript = " ".join(seg.text.strip() for seg in segments).strip()
            logger.debug(
                "Whisper transcribed (lang=%s, prob=%.2f): %r",
                info.language, info.language_probability, transcript,
            )
            return transcript
        except Exception as exc:
            logger.warning("Whisper transcription failed (%s) — trying fallback.", exc)

    # ── 2. speech_recognition fallback ───────────────────────────────────────
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(str(path)) as source:
            audio_data = recognizer.record(source)

        if prefer_online:
            try:
                return recognizer.recognize_google(audio_data)
            except sr.RequestError:
                pass
            except sr.UnknownValueError:
                return ""

        try:
            return recognizer.recognize_sphinx(audio_data)
        except (sr.RequestError, sr.UnknownValueError):
            return ""

    except Exception as exc:
        logger.warning("speech_recognition fallback also failed: %s", exc)
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Text preparation for TTS
# ─────────────────────────────────────────────────────────────────────────────

_PAUSE_REPLACEMENTS = [
    (" — ",  ", "),
    (" —",   ", "),
    ("— ",   ", "),
    ("—",    ", "),
    (" – ",  ", "),
    ("–",    ", "),
    ("\n- ",  " ... "),
    ("\n* ",  " ... "),
    ("\n• ",  " ... "),
    ("\n\n",  " ... "),
    ("\n",    ", "),
]

_MD_HEADER    = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_BOLD_ITAL = re.compile(r"[*_]{1,3}(.*?)[*_]{1,3}", re.DOTALL)
_MD_CODE_BLK  = re.compile(r"```.*?```", re.DOTALL)
_MD_INLINE_CD = re.compile(r"`([^`]+)`")
_MD_URL       = re.compile(r"https?://\S+")
_MD_BRACKET   = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MULTI_SPACE  = re.compile(r" {2,}")
_MULTI_PERIOD = re.compile(r"(\.\s*){3,}")
_MULTI_COMMA  = re.compile(r"(,\s*){2,}")


def prepare_tts_text(text: str) -> str:
    """
    Prepare LLM output for TTS.
    Strips markdown artifacts while preserving spoken-style patterns
    (ellipsis beats, em-dash pauses, fillers) that improve prosody.
    """
    text = _MD_CODE_BLK.sub(" ... code block ... ", text)
    text = _MD_HEADER.sub("", text)
    text = _MD_BRACKET.sub(r"\1", text)
    text = _MD_BOLD_ITAL.sub(r"\1", text)
    text = _MD_INLINE_CD.sub(r"\1", text)
    text = _MD_URL.sub("link", text)
    for old, new in _PAUSE_REPLACEMENTS:
        text = text.replace(old, new)
    text = _MULTI_PERIOD.sub("... ", text)
    text = _MULTI_COMMA.sub(", ", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# TTS — Kokoro (primary) → edge-tts (fallback) → pyttsx3 (last resort)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_KOKORO_VOICE = "af_sarah"
DEFAULT_EDGE_VOICE   = "en-US-AriaNeural"


def _get_kokoro_voice() -> str:
    return os.getenv("SECOND_BRAIN_KOKORO_VOICE", DEFAULT_KOKORO_VOICE).strip() \
           or DEFAULT_KOKORO_VOICE


def _get_edge_voice() -> str:
    return os.getenv("SECOND_BRAIN_TTS_VOICE", DEFAULT_EDGE_VOICE).strip() \
           or DEFAULT_EDGE_VOICE


def _try_kokoro(text: str, out_path: Path) -> str | None:
    """
    Generate speech with Kokoro ONNX.
    Returns output path string on success, None on any failure.
    Saves as WAV at 24 kHz (Kokoro's native sample rate).
    """
    model = _get_kokoro_model()
    if model is None:
        return None

    try:
        import soundfile as sf

        voice = _get_kokoro_voice()
        speed = float(os.getenv("SECOND_BRAIN_KOKORO_SPEED", "1.0"))
        speed = max(0.5, min(2.0, speed))

        # Verify voice exists — voices is a numpy structured array keyed by name
        available = model.get_voices()
        if voice not in available:
            if available:
                voice = available[0]
                logger.warning(
                    "Kokoro voice '%s' not found, using '%s' instead",
                    _get_kokoro_voice(), voice,
                )
            else:
                logger.warning("No Kokoro voices available")
                return None

        # model.create() is synchronous — safe to call from a background thread
        samples, sample_rate = model.create(
            text,
            voice=voice,
            speed=speed,
            lang="en-us",
            trim=True,
        )

        wav_path = out_path.with_suffix(".wav")
        sf.write(str(wav_path), samples, sample_rate)
        logger.debug(
            "Kokoro generated %s (%.2fs audio)",
            wav_path.name,
            len(samples) / sample_rate,
        )
        return str(wav_path)

    except (AssertionError, Exception) as exc:
        logger.warning("Kokoro TTS failed (%s) — falling back to edge-tts.", exc)
        return None


def _try_edge_tts(text: str, out_path: Path) -> str | None:
    """
    Generate speech with edge-tts (Microsoft neural, requires internet).
    Returns output path string on success, None on any failure.
    """
    async def _run():
        try:
            import edge_tts
        except ImportError:
            return None

        voice   = _get_edge_voice()
        tmp_mp3 = out_path.with_suffix(".mp3")

        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(tmp_mp3))

        try:
            from pydub import AudioSegment
            AudioSegment.from_mp3(str(tmp_mp3)).export(
                str(out_path.with_suffix(".wav")), format="wav"
            )
            tmp_mp3.unlink(missing_ok=True)
            return str(out_path.with_suffix(".wav"))
        except Exception:
            mp3_path = out_path.with_suffix(".mp3")
            if tmp_mp3 != mp3_path:
                tmp_mp3.rename(mp3_path)
            return str(mp3_path)

    try:
        return asyncio.run(_run())
    except Exception as exc:
        logger.warning("edge-tts failed (%s) — falling back to pyttsx3.", exc)
        return None


def _try_pyttsx3(text: str, out_path: Path) -> str | None:
    """Last-resort TTS using pyttsx3 (offline, robotic quality)."""
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate",   int(os.getenv("SECOND_BRAIN_TTS_RATE",   "155")))
        engine.setProperty("volume", float(os.getenv("SECOND_BRAIN_TTS_VOLUME", "1.0")))

        voices       = engine.getProperty("voices") or []
        female_terms = (
            "zira", "hazel", "aria", "jenny", "samantha", "susan",
            "eva", "catherine", "sonia", "female", "woman",
        )
        ranked = sorted(
            [(sum(5 for t in female_terms if t in
                  f"{getattr(v,'name','')} {getattr(v,'id','')}".lower()), v.id)
             for v in voices],
            reverse=True,
        )
        if ranked:
            engine.setProperty("voice", ranked[0][1])

        engine.save_to_file(text, str(out_path))
        engine.runAndWait()
        return str(out_path)

    except Exception as exc:
        logger.error("pyttsx3 TTS also failed: %s", exc)
        return None


def tts_to_wav(text: str, out_path) -> str:
    """
    Generate speech and save to out_path.
    Returns the actual path used (extension may differ from out_path).

    Priority: Kokoro (local neural) → edge-tts (cloud neural) → pyttsx3 (offline robotic)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = prepare_tts_text(text)

    if not text.strip():
        raise ValueError("TTS received empty text after preparation")

    result = _try_kokoro(out_path=out_path, text=text)
    if result:
        return result

    result = _try_edge_tts(out_path=out_path, text=text)
    if result:
        return result

    result = _try_pyttsx3(out_path=out_path, text=text)
    if result:
        return result

    raise RuntimeError(
        "All TTS engines failed (Kokoro, edge-tts, and pyttsx3). "
        "Check logs for details."
    )
