#!/usr/bin/env python3
"""Evaluate a native ChrissyGPT checkpoint on a held-out UTF-8 text corpus."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-engine"))
from chrissy_model import ChrissyGPT, VOCAB_SIZE, encode, decode

class TextWindows(Dataset):
    def __init__(self, path: Path, context: int):
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8").strip()
        if len(text.encode("utf-8")) < context + 2:
            raise ValueError("Evaluation corpus is too small for the checkpoint context.")
        self.ids = torch.tensor(encode(text) + [257], dtype=torch.long)
        self.context = context
    def __len__(self):
        # Ceiling division ensures every held-out token is scored exactly once.
        return (len(self.ids) - 1 + self.context - 1) // self.context
    def __getitem__(self, index):
        start = index * self.context
        block = self.ids[start:start + self.context + 1].tolist()
        if len(block) < self.context + 1:
            block.extend([256] * (self.context + 1 - len(block)))
        block = torch.tensor(block, dtype=torch.long)
        return block[:-1], block[1:]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True, help="Held-out plain-text file; never use training data.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0, help="0 evaluates all batches.")
    parser.add_argument("--sample-prompt", default="Chrissy:")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    cfg = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    if cfg.get("architecture") != "ChrissyGPT" or cfg.get("initialization") != "random_normal" or cfg.get("pretrained_source") is not None or cfg.get("vocab_size") != VOCAB_SIZE:
        parser.error("Checkpoint does not satisfy the native from-scratch ChrissyGPT policy.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChrissyGPT(cfg["width"], cfg["layers"], cfg["heads"], cfg["context"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint / "model.pt", map_location=device, weights_only=True), strict=True)
    model.eval()
    loader = DataLoader(TextWindows(args.text, cfg["context"]), batch_size=args.batch_size)
    total = tokens = batches = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = torch.nn.functional.cross_entropy(
                model(x).reshape(-1, VOCAB_SIZE), y.reshape(-1),
                reduction="sum", ignore_index=256
            )
            valid_tokens = int((y != 256).sum().item())
            total += float(loss); tokens += valid_tokens; batches += 1
            if args.max_batches and batches >= args.max_batches:
                break
        ids = torch.tensor([encode(args.sample_prompt)], dtype=torch.long, device=device)
        for _ in range(args.max_new_tokens):
            logits = model(ids[:, -cfg["context"]:])[:, -1, :]
            logits[:, 256] = -float("inf")
            next_id = int(torch.argmax(logits, dim=-1).item())
            if next_id == 257:
                break
            ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    loss = total / max(tokens, 1)
    print(json.dumps({
        "checkpoint": str(args.checkpoint), "evaluation_file": str(args.text),
        "device": str(device), "tokens_scored": tokens, "batches": batches,
        "cross_entropy_loss": loss, "perplexity": math.exp(min(loss, 20)),
        "greedy_sample": decode(ids[0].tolist()[len(encode(args.sample_prompt)):]),
        "warning": "Perplexity alone does not measure assistant quality, factuality, safety or multilingual usefulness."
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
