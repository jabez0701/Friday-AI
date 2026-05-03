import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "learning_state.json"


def load_state():
    if not STATE_FILE.exists():
        return {}
    
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except:
        return {}  # 🛑 fix for your earlier crash


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def update_learning(topic):
    state = load_state()

    # 🧠 Ensure topic exists
    if topic not in state:
        state[topic] = {}

    # 🧠 Ensure count exists (fix old broken state)
    if "count" not in state[topic]:
        state[topic]["count"] = 0

    state[topic]["count"] += 1

    save_state(state)


def get_learning_hint(topic):
    state = load_state()

    if topic not in state or "count" not in state[topic]:
        return ""

    count = state[topic]["count"]

    if count == 1:
        return "first exposure"
    elif count <= 3:
        return "repeated exposure"
    else:
        return "stagnation"
