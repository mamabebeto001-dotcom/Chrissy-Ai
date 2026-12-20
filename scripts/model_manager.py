"""Inspect Chrissy's own checkpoint; never downloads third-party models."""
from __future__ import annotations
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"models"/"chrissy-small"
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("command",choices=["status","config"]); a=p.parse_args()
 config=MODEL/"config.json"; weights=MODEL/"model.pt"; tokenizer=MODEL/"tokenizer.json"
 ready=config.is_file() and weights.is_file() and tokenizer.is_file()
 if a.command=="status":
  print("ChrissyGPT: "+("checkpoint installed" if ready else "not trained/installed"))
  print(f"Directory: {MODEL}")
  return 0 if ready else 1
 if not config.exists():
  print("No model config found. Train Chrissy from scratch first."); return 1
 print(json.dumps(json.loads(config.read_text(encoding="utf-8")),indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
