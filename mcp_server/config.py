# mcp_server/config.py
from pathlib import Path
import os

VAULT_PATH = Path(os.getenv("SECOND_BRAIN_VAULT_PATH", "C:/Users/sfs24/Documents/Obsidian Vault/VOID"))
ALLOWED_EXTENSIONS = {".md"}

MAX_FILE_SIZE_MB = 2  # safety valve
