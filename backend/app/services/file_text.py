"""Text extraction for plain-text uploads with conservative size and encoding limits."""
from pathlib import PurePath

MAX_TEXT_BYTES = 2 * 1024 * 1024
ALLOWED_TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".yaml", ".yml", ".xml"}


def extract_plain_text(filename: str, content: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in ALLOWED_TEXT_SUFFIXES:
        raise ValueError(f"Unsupported text file type: {suffix or 'no extension'}")
    if len(content) > MAX_TEXT_BYTES:
        raise ValueError("File exceeds the 2 MiB text extraction limit")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must use UTF-8 text encoding") from exc
