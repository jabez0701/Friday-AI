# mcp_server/vault_reader.py
from pathlib import Path
from .config import VAULT_PATH, ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB

def is_safe_path(path: Path) -> bool:
    try:
        path.resolve().relative_to(VAULT_PATH.resolve())
        return True
    except ValueError:
        return False


def list_notes():
    notes = []
    for file in VAULT_PATH.rglob("*"):
        if file.suffix in ALLOWED_EXTENSIONS and file.is_file():
            # Always use forward slashes so paths are URL-safe cross-platform
            rel = file.relative_to(VAULT_PATH).as_posix()
            notes.append({
                "path": rel,
                "modified": file.stat().st_mtime
            })
    return notes


def _normalise(relative_path: str) -> Path:
    """
    Robustly turn a relative path string (which may use forward slashes,
    backslashes, URL-encoded separators, or +-encoded spaces) into a
    proper Path object so Windows vault paths resolve correctly.
    """
    from urllib.parse import unquote_plus
    # Decode %XX and + → space in one pass
    decoded = unquote_plus(relative_path)
    # Normalise both slash styles to the OS separator
    normalised = decoded.replace("/", "\\").replace("\\", "/")
    return Path(normalised)


def read_note(relative_path: str):
    file_path = VAULT_PATH / _normalise(relative_path)

    if not is_safe_path(file_path):
        raise ValueError("Unsafe path")

    if file_path.suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type")

    if not file_path.exists():
        raise ValueError(f"Note not found: {relative_path}")

    if file_path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError("File too large")

    return {
        "path": relative_path,
        "content": file_path.read_text(encoding="utf-8"),
        "modified": file_path.stat().st_mtime
    }
