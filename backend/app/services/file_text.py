"""Bounded text extraction for supported source and office document uploads."""
from io import BytesIO
from pathlib import PurePath
from zipfile import BadZipFile, ZipFile

MAX_TEXT_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_CHARS = 2_000_000
MAX_ARCHIVE_UNPACKED_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 2_000
MAX_COMPRESSION_RATIO = 200
MAX_PDF_PAGES = 200
MAX_WORKBOOK_SHEETS = 100
MAX_WORKSHEET_ROWS = 50_000

ALLOWED_TEXT_SUFFIXES = {
    ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".tsx",
    ".jsx", ".html", ".css", ".yaml", ".yml", ".xml",
}
DOCUMENT_SUFFIXES = {".pdf", ".docx", ".xlsx"}


def _check_office_archive(content: bytes) -> None:
    """Reject ZIP bombs and pathological Office containers before parsing."""
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ARCHIVE_ENTRIES:
                raise ValueError("Office document contains too many internal files")
            unpacked = sum(item.file_size for item in entries)
            if unpacked > MAX_ARCHIVE_UNPACKED_BYTES:
                raise ValueError("Office document expands beyond the 64 MiB safety limit")
            for item in entries:
                if item.file_size > 0 and item.file_size / max(item.compress_size, 1) > MAX_COMPRESSION_RATIO:
                    raise ValueError("Office document has an unsafe compression ratio")
    except BadZipFile as exc:
        raise ValueError("The document is invalid, damaged, or could not be read") from exc


def _check_output(text: str) -> str:
    if len(text) > MAX_EXTRACTED_CHARS:
        raise ValueError("Extracted document text exceeds the 2 million character safety limit")
    return text


def extract_plain_text(filename: str, content: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in ALLOWED_TEXT_SUFFIXES:
        raise ValueError(f"Unsupported text file type: {suffix or 'no extension'}")
    if len(content) > MAX_TEXT_BYTES:
        raise ValueError("File exceeds the 10 MiB extraction limit")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must use UTF-8 text encoding") from exc
    if "\ufffd" in text:
        raise ValueError("File contains invalid UTF-8 replacement characters")
    return _check_output(text)


def extract_document_text(filename: str, content: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if len(content) > MAX_TEXT_BYTES:
        raise ValueError("File exceeds the 10 MiB extraction limit")
    if suffix in ALLOWED_TEXT_SUFFIXES:
        return extract_plain_text(filename, content)
    if suffix not in DOCUMENT_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")

    if suffix in {".docx", ".xlsx"}:
        _check_office_archive(content)

    try:
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted:
                raise ValueError("Password-protected PDF files are not supported")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise ValueError(f"PDF exceeds the {MAX_PDF_PAGES}-page extraction limit")
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(
                f"[Page {i + 1}]\n{page}"
                for i, page in enumerate(pages)
                if page.strip()
            )
        elif suffix == ".docx":
            from docx import Document

            doc = Document(BytesIO(content))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text.replace("\n", " ").strip() for cell in row.cells))
            text = "\n".join(parts)
        else:
            from openpyxl import load_workbook

            book = load_workbook(BytesIO(content), read_only=True, data_only=True)
            parts = []
            try:
                if len(book.worksheets) > MAX_WORKBOOK_SHEETS:
                    raise ValueError(f"Workbook exceeds the {MAX_WORKBOOK_SHEETS}-sheet extraction limit")
                total_rows = 0
                for sheet in book.worksheets:
                    parts.append(f"[Sheet: {sheet.title}]")
                    for row in sheet.iter_rows(values_only=True):
                        total_rows += 1
                        if total_rows > MAX_WORKSHEET_ROWS:
                            raise ValueError(f"Workbook exceeds the {MAX_WORKSHEET_ROWS}-row extraction limit")
                        values = [str(v) if v is not None else "" for v in row]
                        if any(values):
                            parts.append(" | ".join(values))
                        if sum(map(len, parts)) > MAX_EXTRACTED_CHARS:
                            raise ValueError("Extracted document text exceeds the 2 million character safety limit")
            finally:
                book.close()
            text = "\n".join(parts)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The document is invalid, damaged, or could not be read") from exc

    if not text.strip():
        raise ValueError("No extractable text was found in this file")
    return _check_output(text)
