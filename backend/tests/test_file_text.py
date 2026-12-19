import pytest
from app.services.file_text import extract_plain_text


def test_extract_utf8_text():
    assert extract_plain_text("notes.txt", "Muraho".encode()) == "Muraho"


def test_reject_binary_or_unsupported_file():
    with pytest.raises(ValueError):
        extract_plain_text("photo.png", b"data")


def test_reject_invalid_utf8():
    with pytest.raises(ValueError):
        extract_plain_text("notes.txt", b"\xff\xfe")
