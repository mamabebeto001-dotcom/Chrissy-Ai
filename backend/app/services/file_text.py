"""Bounded text extraction for supported source and office document uploads."""
from io import BytesIO
from pathlib import PurePath
MAX_TEXT_BYTES=10*1024*1024
ALLOWED_TEXT_SUFFIXES={".txt",".md",".csv",".json",".py",".js",".ts",".tsx",".jsx",".html",".css",".yaml",".yml",".xml"}
DOCUMENT_SUFFIXES={".pdf",".docx",".xlsx"}
def extract_plain_text(filename:str,content:bytes)->str:
 suffix=PurePath(filename).suffix.lower()
 if suffix not in ALLOWED_TEXT_SUFFIXES: raise ValueError(f"Unsupported text file type: {suffix or 'no extension'}")
 if len(content)>MAX_TEXT_BYTES: raise ValueError("File exceeds the 10 MiB extraction limit")
 try:
  text=content.decode("utf-8-sig")
 except UnicodeDecodeError as exc: raise ValueError("File must use UTF-8 text encoding") from exc
 if "\ufffd" in text: raise ValueError("File contains invalid UTF-8 replacement characters")
 return text
def extract_document_text(filename:str,content:bytes)->str:
 suffix=PurePath(filename).suffix.lower()
 if len(content)>MAX_TEXT_BYTES: raise ValueError("File exceeds the 10 MiB extraction limit")
 if suffix in ALLOWED_TEXT_SUFFIXES: return extract_plain_text(filename,content)
 if suffix not in DOCUMENT_SUFFIXES: raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")
 try:
  if suffix==".pdf":
   from pypdf import PdfReader
   reader=PdfReader(BytesIO(content),strict=False)
   if reader.is_encrypted: raise ValueError("Password-protected PDF files are not supported")
   pages=[page.extract_text() or "" for page in reader.pages]
   text="\n\n".join(f"[Page {i+1}]\n{page}" for i,page in enumerate(pages) if page.strip())
  elif suffix==".docx":
   from docx import Document
   doc=Document(BytesIO(content)); parts=[p.text for p in doc.paragraphs if p.text.strip()]
   for table in doc.tables:
    for row in table.rows: parts.append(" | ".join(cell.text.replace("\n"," ").strip() for cell in row.cells))
   text="\n".join(parts)
  else:
   from openpyxl import load_workbook
   book=load_workbook(BytesIO(content),read_only=True,data_only=True); parts=[]
   try:
    for sheet in book.worksheets:
     parts.append(f"[Sheet: {sheet.title}]")
     for row in sheet.iter_rows(values_only=True):
      values=[str(v) if v is not None else "" for v in row]
      if any(values): parts.append(" | ".join(values))
   finally: book.close()
   text="\n".join(parts)
 except ValueError: raise
 except Exception as exc: raise ValueError("The document is invalid, damaged, or could not be read") from exc
 if not text.strip(): raise ValueError("No extractable text was found in this file")
 return text
