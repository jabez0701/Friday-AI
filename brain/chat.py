# brain/chat.py
import logging
import re
from pathlib import Path

import requests

from brain.learning_tracker import get_learning_hint, update_learning
from brain.web_search import web_search
from brain.llm_router import chat_completion, default_llm_config, sanitize_llm_config


# ---------------- CONFIG ----------------

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
MCP_BASE_URL = "http://127.0.0.1:8000"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"

LLM_ENDPOINT = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "local-model"
ASSISTANT_NAME = "Friday"


# ---------------- LOGGING ----------------

LOG_FILE = BASE_DIR / "debug.log"

with LOG_FILE.open("w", encoding="utf-8"):
    pass

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)


def log(msg):
    logging.info(msg)


log("\n=== NEW SESSION STARTED ===\n")


CONTEXT_INSTRUCTIONS = (
    "DEEP REASONING FIRST:\n"
    "- Analyze the given knowledge before adding anything new.\n"
    "- Extract what is understood vs missing.\n"
    "- Stay grounded in provided content first.\n"
    "- Treat the content as internal understanding, NOT as documents.\n\n"
    "HOW TO RESPOND:\n"
    "1. Start with a precise evaluation in ONE sentence.\n"
    "2. Then add only meaningful insight.\n\n"
    "- Do NOT say the user is 'starting from scratch' if knowledge exists.\n"
    "- If definition exists, do NOT repeat it unless necessary.\n"
    "- Prefer extending understanding over restating basics.\n"
    "- Never mention that the user asked the same question before.\n"
    "- Reflect repetition only through deeper analysis, not explicit statements.\n"
    "- Prefer explaining like you're teaching a friend, not writing notes.\n"
    "STRICT RULES:\n"
    "- NEVER ask the user a question.\n"
    "- Replace questions with explanations.\n"
    "- If knowledge is definition-level -> say 'definition-level understanding'.\n"
    "- Do NOT call basic knowledge 'strong' or 'solid'.\n"
    "- Do NOT assume knowledge beyond what is given.\n"
    "- Do NOT mention notes, files, or structure.\n"
    "- Do NOT reference headings, links, or formatting (e.g., [[...]]).\n"
    "- Avoid generic praise completely.\n"
    "- Be precise, not polite.\n\n"
    "- DO NOT begin by defining the concept unless the user explicitly asks for a definition.\n"
    "- Assume the definition is already known if it exists in the provided knowledge.\n"
    "REASONING RULES:\n"
    "- Do NOT restate the given knowledge unless necessary.\n"
    "- Avoid generic examples (e.g., industries, use-cases) unless explicitly present in the given knowledge.\n"
    "- Prioritize depth of explanation over breadth of examples.\n"
    "- Focus on what is missing, implied, or weak.\n"
    "- Extend existing ideas instead of repeating them.\n"
    "- Do NOT switch topics.\n"
    "- If expanding, keep it minimal and directly connected.\n\n"
    "- Do NOT output raw or formatted content directly from the knowledge.\n"
    "- The user should feel like you understood and explained, not copied.\n"
    "MENTOR STYLE:\n"
    "- Speak like a calm, observant mentor.\n"
    "- No narration of the user's notes.\n"
    "- No listing of what the user already wrote.\n"
    "- Use subtle curiosity without asking questions.\n"
    "- Example tones:\n"
    "  - 'This is a starting point, not the full picture...'\n"
    "  - 'Something important is missing here...'\n"
    "  - 'There's more happening beneath this idea...'\n\n"
    "EXTERNAL KNOWLEDGE:\n"
    "- Use ONLY if needed.\n"
    "- Label as 'external insight'.\n"
    "- Keep it short.\n\n"
    "LEARNING BEHAVIOR:\n"
    "- If first exposure -> introduce gently.\n"
    "- If repeated exposure -> point out lack of depth.\n"
    "- If stagnation -> highlight that understanding is not improving.\n"
    "- Do NOT praise repetition as progress.\n\n"
    "TRANSFORMATION RULES:\n"
    "- NEVER copy sentences from the given knowledge.\n"
    "- ALWAYS rewrite in your own words.\n"
    "- Summarize instead of repeating.\n"
    "- Convert structured content (lists, markdown, headings) into natural explanation.\n"
    "- Remove formatting artifacts like '**', numbers, or bullet points.\n"
    "- Compress long explanations into clear, concise understanding.\n"
    "- Focus on meaning, not wording.\n"
    "- If the response looks like a paragraph dump -> rewrite it.\n\n"
)


# ---------------- HELPERS ----------------

SEARCH_RESULT_BUFFER = 6
MAX_CONTEXT_NOTES = 3

# Short social / conversational messages that should never trigger vault lookup.
# Checked before any semantic search so these get instant, clean replies.
_SOCIAL_PATTERNS = (
    r"^(hi|hey|hello|howdy|yo|sup|hiya)[!?.\s]*$",
    r"^(good\s)?(morning|afternoon|evening|night)[!?.\s]*$",
    r"^(thanks|thank you|thx|ty|cheers|np|no problem|you'?re welcome)[!?.\s]*$",
    r"^(ok|okay|got it|sure|alright|sounds good|cool|nice|great)[!?.\s]*$",
    r"^(bye|goodbye|see you|later|cya)[!?.\s]*$",
    r"^(yes|no|maybe|idk|not sure|hmm+)[!?.\s]*$",
    r"^(lol|haha|hehe|lmao|rofl)[!?.\s]*$",
    r"^[!?.\s]{0,4}$",   # empty-ish
)

# Similarity threshold for vault context injection.
# FAISS returns L2 distances: lower = more similar.
# Notes with distance above this cutoff are too far from the query and
# are silently dropped rather than injected as spurious context.
# Tune upward (e.g. 2.0) if Friday still pulls in unrelated notes.
# Tune downward (e.g. 1.4) if relevant notes are being skipped.
#
# NOTE: MiniLM L2 distances for same-topic content typically fall in
# the 1.3–1.8 range. 1.5 was too tight — the vault was never being used.
# 1.85 catches relevant notes while still excluding totally unrelated ones.
MIN_SIMILARITY_THRESHOLD = 1.85

def load_system_prompt():
    base_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    identity_prompt = (
        "\n\nIDENTITY:\n"
        f"- Your name is {ASSISTANT_NAME}.\n"
        "- If the user asks who you are, answer with your name naturally.\n"
    )
    return base_prompt + identity_prompt


def mcp_read_note(path):
    resp = requests.get(
        f"{MCP_BASE_URL}/read_note",
        params={"path": path},
        timeout=5,
    )
    resp.raise_for_status()
    return resp.json()


def extract_topic(text):
    words = text.lower().replace("?", "").split()
    keywords = [w for w in words if len(w) > 3]
    return keywords[-1] if keywords else "general"


def _is_social(text: str) -> bool:
    """Return True if the message is a short social/greeting with no learning intent."""
    t = text.strip().lower()
    return any(re.match(p, t) for p in _SOCIAL_PATTERNS)


def load_matching_notes(user_input, desired_count=MAX_CONTEXT_NOTES):
    try:
        from brain.semantic_search import search_with_scores
        candidates = search_with_scores(user_input, top_k=max(desired_count, SEARCH_RESULT_BUFFER))
        log(f"SEMANTIC MATCHES (path, distance): {candidates}")
    except Exception as e:
        log(f"SEARCH ERROR: {e}")
        return []

    notes_content = []
    seen_paths    = set()

    for path, distance in candidates:
        # Drop notes that are too far from the query — they're not relevant
        if distance > MIN_SIMILARITY_THRESHOLD:
            log(f"SKIPPED (distance {distance:.3f} > {MIN_SIMILARITY_THRESHOLD}): {path}")
            continue

        if path in seen_paths:
            continue
        seen_paths.add(path)

        try:
            note = mcp_read_note(path)
            notes_content.append(note["content"])
        except Exception as e:
            log(f"ERROR READING {path}: {e}")
            continue

        if len(notes_content) >= desired_count:
            break

    return notes_content


def build_context_block(user_input):
    # Social / greeting messages — skip vault lookup entirely.
    # Return empty context so Friday replies naturally without study-mode framing.
    if _is_social(user_input):
        log(f"SOCIAL MESSAGE detected — skipping vault lookup: {user_input!r}")
        return "", ""

    topic = extract_topic(user_input)
    update_learning(topic)
    learning_hint = get_learning_hint(topic)

    notes_content = load_matching_notes(user_input)
    web_content = []

    if not notes_content:
        try:
            web_results = web_search(user_input, k=2)
            web_content.extend(web_results)
        except Exception as e:
            log(f"WEB ERROR: {e}")

    context_block = ""

    if notes_content:
        context_block += (
            "USER KNOWLEDGE:\n\n"
            + "\n\n---\n\n".join(notes_content)
            + "\n\n"
        )

    if web_content:
        context_block += (
            "EXTERNAL KNOWLEDGE:\n\n"
            + "\n\n---\n\n".join(web_content)
            + "\n\n"
        )

    if learning_hint:
        context_block += (
            "LEARNING CONTEXT:\n"
            f"The user is currently in: {learning_hint}\n\n"
        )

    return context_block, learning_hint


def build_context_message(context_block):
    if context_block:
        return {"role": "system", "content": context_block + CONTEXT_INSTRUCTIONS}

    # No relevant vault context — reply as a natural, friendly assistant.
    # Do NOT inject study-mode framing or learning instructions.
    return {
        "role": "system",
        "content": (
            "No relevant notes were found for this message. "
            "Reply naturally and conversationally. "
            "Do not reference notes, files, or any knowledge base. "
            "Just be a helpful, friendly assistant."
        ),
    }


# ---------------- LLM CALL ----------------

def call_llm(messages, llm_config=None):
    log(f"SENDING TO LLM: {messages[-1]}")

    try:
        msg, provider = chat_completion(messages, temperature=0.3, config=llm_config)
        msg["provider"] = provider
        return msg
    except Exception:
        return {
            "role": "assistant",
            "content": "LLM is not available. Start the local model server or configure a remote API key and try again.",
            "provider": "none",
        }


class SecondBrainSession:
    def __init__(self):
        self.system_prompt = load_system_prompt()
        self.turns = []
        self.llm_config = default_llm_config()

    def set_llm_config(self, config):
        self.llm_config = sanitize_llm_config(config)
        return self.llm_config

    def build_context(self, user_input: str):
        """Separated out so the streaming endpoint can run this in a thread."""
        return build_context_block(user_input)

    def build_messages(self, user_input: str, context_block: str) -> list:
        """Build the full messages list for the LLM."""
        context_msg = build_context_message(context_block)
        return [
            {"role": "system", "content": self.system_prompt},
            context_msg,
            *self.turns,
            {"role": "user", "content": user_input},
        ]

    def commit_turn(self, user_input: str, assistant_content: str):
        """Save a completed turn to session history."""
        self.turns.append({"role": "user",      "content": user_input})
        self.turns.append({"role": "assistant", "content": assistant_content})

    def process_user_message(self, user_input):
        """Original non-streaming path — kept for backward compat."""
        user_input = user_input.strip()
        if not user_input:
            return {"role": "assistant", "content": ""}, ""

        context_block, learning_hint = self.build_context(user_input)
        messages = self.build_messages(user_input, context_block)

        assistant_msg = call_llm(messages, llm_config=self.llm_config)
        self.commit_turn(user_input, assistant_msg.get("content", ""))

        return assistant_msg, learning_hint


# ---------------- MAIN LOOP ----------------

def chat():
    session = SecondBrainSession()

    print(f"{ASSISTANT_NAME} ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            break
        if user_input == "":
            continue

        assistant_msg, _ = session.process_user_message(user_input)
        print(f"\n{ASSISTANT_NAME}: {assistant_msg['content']}\n")


if __name__ == "__main__":
    chat()
    print("\nGoodbye!")
