#!/usr/bin/env python3
"""Train ChrissyGPT from random initialization on reviewed plain-text corpora."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SPECIAL={"bos":256,"eos":257,"pad":258,"vocab_size":259}

def load_text(paths):
    chunks=[]
    for path in paths:
        p=Path(path)
        if not p.is_file(): raise ValueError(f"Corpus file not found: {p}")
        text=p.read_text(encoding="utf-8").strip()
        if text: chunks.append(text)
    if not chunks: raise ValueError("Corpus is empty")
    return "\n\n".join(chunks)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",action="append",required=True,help="Reviewed UTF-8 .txt corpus; repeatable")
    ap.add_argument("--validation",action="append",required=True,help="Held-out UTF-8 .txt corpus; repeatable")
    ap.add_argument("--output",type=Path,default=ROOT/"models"/"chrissy-small")
    ap.add_argument("--epochs",type=int,default=1)
    ap.add_argument("--steps",type=int,default=0,help="Optional hard cap; 0 means full epochs")
    ap.add_argument("--context",type=int,default=256)
    ap.add_argument("--width",type=int,default=256)
    ap.add_argument("--layers",type=int,default=4)
    ap.add_argument("--heads",type=int,default=4)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--learning-rate",type=float,default=3e-4)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    if min(args.epochs,args.context,args.width,args.layers,args.heads,args.batch_size)<=0 or args.learning_rate<=0:
        ap.error("Training dimensions, epochs and learning rate must be positive")
    try:
        import torch
        from ai_engine_placeholder import nothing
    except ImportError:
        pass
    from ai_engine_placeholder import nothing
if __name__=="__main__": main()
