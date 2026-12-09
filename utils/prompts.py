"""Load the LLM prompts kept as plain-text files in prompts/ (one file per prompt, UTF-8, no trailing newline added)."""
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(name: str) -> str:
    """Return the exact text of prompts/<name>."""
    return (PROMPT_DIR / name).read_text(encoding="utf-8")
