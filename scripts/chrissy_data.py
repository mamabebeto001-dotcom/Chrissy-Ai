"""Validated normalized instruction dataset reader."""
from __future__ import annotations
import json
from pathlib import Path
FIELDS={"id","source","task","language","input","target","split"}
def read_records(paths):
 rows=[]; seen=set()
 for path in paths:
  with Path(path).open(encoding="utf-8") as stream:
   for line_no,line in enumerate(stream,1):
    if not line.strip(): continue
    try: row=json.loads(line)
    except json.JSONDecodeError as exc: raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    if not isinstance(row,dict) or not FIELDS.issubset(row): raise ValueError(f"{path}:{line_no}: missing normalized fields")
    if row["split"] not in {"train","validation"}: continue
    for key in ("id","source","task","language","input","target"):
     if not isinstance(row[key],str) or not row[key].strip(): raise ValueError(f"{path}:{line_no}: invalid {key}")
    if row["id"] in seen: raise ValueError(f"Duplicate record id: {row['id']}")
    seen.add(row["id"]); rows.append(row)
 train=[r for r in rows if r["split"]=="train"]; validation=[r for r in rows if r["split"]=="validation"]
 if not train: raise ValueError("No train records found.")
 if not validation: raise ValueError("No validation records found.")
 return train,validation
