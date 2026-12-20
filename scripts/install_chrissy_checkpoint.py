#!/usr/bin/env python3
"""Download and verify a Chrissy-native checkpoint from a Hugging Face model repo."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,help="Hugging Face model repo ID, e.g. account/chrissygpt")
    parser.add_argument("--output",type=Path,default=ROOT/"models/chrissy-small")
    parser.add_argument("--token",default=os.getenv("HF_TOKEN"),help="Optional HF token; prefer HF_TOKEN environment variable")
    args=parser.parse_args()
    if "/" not in args.repo or len(args.repo.split("/"))!=2:
        parser.error("--repo must be an account/model repository ID")
    destination=args.output.resolve()
    destination.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=args.repo,repo_type="model",local_dir=str(destination),token=args.token,
                      allow_patterns=["config.json","model.pt","tokenizer.json","training_manifest.json","dataset_provenance.json"])
    required=("config.json","model.pt","tokenizer.json")
    missing=[name for name in required if not (destination/name).is_file()]
    if missing: raise SystemExit("Checkpoint incomplete; missing: "+", ".join(missing))
    cfg=json.loads((destination/"config.json").read_text(encoding="utf-8"))
    if cfg.get("architecture")!="ChrissyGPT" or cfg.get("initialization")!="random_normal" or cfg.get("pretrained_source") is not None:
        raise SystemExit("Rejected checkpoint: provenance does not match native ChrissyGPT from-scratch policy.")
    tok=json.loads((destination/"tokenizer.json").read_text(encoding="utf-8"))
    if tok.get("type")!="chrissy_utf8_byte_v1" or tok.get("vocab_size")!=258:
        raise SystemExit("Rejected checkpoint: unexpected tokenizer metadata.")
    print(f"Verified ChrissyGPT checkpoint installed at: {destination}")
    print("Restart the backend. Install PyTorch with backend/requirements-training.txt to enable inference.")

if __name__=="__main__": main()
