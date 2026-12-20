from io import BytesIO

import pytest
from docx import Document
from openpyxl import Workbook
from pypdf import PdfWriter

from app.services.file_text import extract_document_text, extract_plain_text


def test_extract_utf8_text():
    assert extract_plain_text("notes.txt", "Muraho".encode()) == "Muraho"


def test_reject_binary_or_unsupported_file():
    with pytest.raises(ValueError):
        extract_plain_text("photo.png", b"data")


def test_reject_invalid_utf8():
    with pytest.raises(ValueError):
        extract_plain_text("notes.txt", bytes([0xff, 0xfe]))


def test_extract_docx_paragraphs_and_tables():
    document = Document()
    document.add_paragraph("Chrissy document")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Kevin"
    stream = BytesIO()
    document.save(stream)
    result = extract_document_text("notes.docx", stream.getvalue())
    assert "Chrissy document" in result
    assert "Name | Kevin" in result


def test_extract_xlsx_sheet_and_cells():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Students"
    sheet.append(["Name", "Level"])
    sheet.append(["Kevin", 5])
    stream = BytesIO()
    workbook.save(stream)
    result = extract_document_text("data.xlsx", stream.getvalue())
    assert "[Sheet: Students]" in result
    assert "Kevin | 5" in result


def test_extract_pdf_pages():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    stream = BytesIO()
    writer.write(stream)
    with pytest.raises(ValueError, match="No extractable text"):
        extract_document_text("blank.pdf", stream.getvalue())


def test_reject_large_document():
    with pytest.raises(ValueError, match="10 MiB"):
        extract_document_text("large.txt", b"x" * (10 * 1024 * 1024 + 1))


def test_reject_unsupported_document():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_document_text("image.png", b"not an image")


def test_reject_office_zip_bomb():
    from zipfile import ZIP_DEFLATED, ZipFile

    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "A" * (1024 * 1024))
    with pytest.raises(ValueError, match="compression ratio"):
        extract_document_text("unsafe.docx", stream.getvalue())


def test_reject_plain_text_over_extracted_character_limit():
    from app.services.file_text import MAX_EXTRACTED_CHARS

    with pytest.raises(ValueError, match="2 million character"):
        extract_plain_text("large.txt", b"a" * (MAX_EXTRACTED_CHARS + 1))
