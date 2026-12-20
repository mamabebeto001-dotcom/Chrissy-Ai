#!/usr/bin/env python3
"""Legacy command name kept only for safe dataset-validation compatibility.

This module does not implement LoRA and never loads a third-party model.
Use scripts/train_from_scratch.py for actual ChrissyGPT training.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
REQUIRED={"id","source","task","language","input","target","split"}

def read_records(paths):
    rows=[]; seen=set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line_no,line in enumerate(stream,1):
                if not line.strip(): continue
                try: row=json.loads(line)
                except json.JSONDecodeError as exc: raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
                if not isinstance(row,dict) or not REQUIRED.issubset(row): raise ValueError(f"{path}:{line_no}: required fields missing")
                if row["split"] not in {"train","validation"}: continue
                if not all(isinstance(row.get(k),str) and row[k].strip() for k in ("id","input","target","language")):
                    raise ValueError(f"{path}:{line_no}: invalid required value")
                if row["id"] in seen: raise ValueError(f"Duplicate record id: {row['id']}")
                seen.add(row["id"]); rows.append(row)
    if not any(r["split"]=="train" for r in rows): raise ValueError("No train records found.")
    if not any(r["split"]=="validation" for r in rows): raise ValueError("No validation records found.")
    return rows

def main():
    import runpy,sys
    target=Path(__file__).with_name("train_from_scratch.py")
    runpy.run_path(str(target),run_name="__main__")
if __name__=="__main__": main()
