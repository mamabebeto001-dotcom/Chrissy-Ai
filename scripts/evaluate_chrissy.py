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

MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024
MAX_MODEL_PARAMETERS = 100_000_000

def validate_evaluation_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("Checkpoint config must be a JSON object.")
    if (cfg.get("architecture") != "ChrissyGPT"
        or cfg.get("initialization") != "random_normal"
        or cfg.get("pretrained_source") is not None
        or cfg.get("tokenizer") != "chrissy_utf8_byte_v1"
        or cfg.get("vocab_size") != VOCAB_SIZE):
        raise ValueError("Checkpoint does not satisfy native ChrissyGPT from-scratch policy.")
    limits = {"width": 1024, "layers": 24, "heads": 16, "context": 4096}
    dims = {}
    for key, maximum in limits.items():
        value = cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > maximum:
            raise ValueError(f"Checkpoint {key} must be an integer between 1 and {maximum}.")
        dims[key] = value
    if dims["width"] % dims["heads"]:
        raise ValueError("Checkpoint width must be divisible by heads.")
    estimated = (12 * dims["layers"] * dims["width"] ** 2
                 + 2 * dims["width"] * VOCAB_SIZE + dims["context"] * dims["width"])
    if estimated > MAX_MODEL_PARAMETERS:
        raise ValueError("Checkpoint exceeds the 100M parameter safety budget.")
    return dims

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
    if args.batch_size < 1 or args.max_batches < 0 or args.max_new_tokens < 0:
        parser.error("batch-size must be positive; max-batches and max-new-tokens cannot be negative")
    config_path = args.checkpoint / "config.json"
    weights_path = args.checkpoint / "model.pt"
    tokenizer_path = args.checkpoint / "tokenizer.json"
    if not config_path.is_file() or not weights_path.is_file() or not tokenizer_path.is_file():
        parser.error("Checkpoint must contain config.json, model.pt and tokenizer.json")
    if config_path.stat().st_size > 64 * 1024 or tokenizer_path.stat().st_size > 16 * 1024:
        parser.error("Checkpoint metadata exceeds safety limits")
    if weights_path.stat().st_size > MAX_CHECKPOINT_BYTES:
        parser.error("Checkpoint weights exceed the 512 MiB safety limit")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        dims = validate_evaluation_config(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    tokenizer_meta = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if (not isinstance(tokenizer_meta, dict)
        or tokenizer_meta.get("type") != "chrissy_utf8_byte_v1"
        or tokenizer_meta.get("vocab_size") != VOCAB_SIZE):
        parser.error("Checkpoint tokenizer metadata is invalid or incompatible")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChrissyGPT(dims["width"], dims["layers"], dims["heads"], dims["context"]).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    loader = DataLoader(TextWindows(args.text, dims["context"]), batch_size=args.batch_size)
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
            logits = model(ids[:, -dims["context"]:])[:, -1, :]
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
