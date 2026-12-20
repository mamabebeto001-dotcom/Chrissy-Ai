#!/usr/bin/env python3
"""Fine-tune a local causal LM with LoRA using Chrissy normalized JSONL data.

Only records marked train and validation are accepted. Demo/test records are
never silently promoted into training data.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"id", "source", "task", "language", "input", "target", "split"}
ALLOWED_SPLITS = {"train", "validation"}


def read_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                if not isinstance(row, dict) or not REQUIRED.issubset(row):
                    raise ValueError(f"{path}:{line_number}: required fields missing")
                if row["split"] not in ALLOWED_SPLITS:
                    continue
                if not all(isinstance(row[k], str) and row[k].strip() for k in ("id", "input", "target", "language")):
                    raise ValueError(f"{path}:{line_number}: id/input/target/language must be non-empty strings")
                if row["id"] in seen:
                    raise ValueError(f"Duplicate record id: {row['id']}")
                seen.add(row["id"])
                records.append(row)
    train = [r for r in records if r["split"] == "train"]
    validation = [r for r in records if r["split"] == "validation"]
    if not train:
        raise ValueError("No train records found. Add curated JSONL records with split='train'; demo/test data is excluded.")
    if not validation:
        raise ValueError("No validation records found. Add held-out records with split='validation'.")
    train_ids = {r["id"] for r in train}
    if train_ids.intersection(r["id"] for r in validation):
        raise ValueError("Train/validation record leakage detected.")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", type=Path, required=True, help="Normalized JSONL file; repeat for multiple files")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "adapters" / "chrissy-kinyarwanda")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs <= 0 or args.learning_rate <= 0 or args.batch_size < 1 or args.max_length < 128:
        parser.error("epochs/learning-rate must be positive, batch-size >= 1, max-length >= 128")
    try:
        records = read_records(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    train_rows = [r for r in records if r["split"] == "train"]
    validation_rows = [r for r in records if r["split"] == "validation"]
    print(f"Prepared {len(train_rows)} train and {len(validation_rows)} validation records.")
    print(f"Base model: {args.base_model}")
    print("Loading optional training dependencies; model weights may require several GB of disk/RAM.")

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies missing. Install: pip install -r backend/requirements-training.txt"
        ) from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_record(row: dict[str, str]) -> tuple[str, str]:
        prompt = (
            f"<|im_start|>system\nYou are Chrissy AI, a helpful multilingual assistant. "
            f"Respond in the language requested by the user.\n"
            f"<|im_start|>user\n[{row['language']}] {row['input']}\n<|im_start|>assistant\n"
        )
        return prompt, row["target"] + (tokenizer.eos_token or "")

    class SupervisedDataset(Dataset):
        def __init__(self, rows: list[dict[str, str]]):
            self.items = []
            for row in rows:
                prompt, answer = format_record(row)
                prompt_ids = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=args.max_length - 1)["input_ids"]
                answer_ids = tokenizer(answer, add_special_tokens=False, truncation=True, max_length=max(1, args.max_length-len(prompt_ids)))["input_ids"]
                ids = (prompt_ids + answer_ids)[:args.max_length]
                labels = ([-100] * min(len(prompt_ids), len(ids))) + answer_ids
                labels = labels[:len(ids)]
                if not answer_ids:
                    continue
                self.items.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
            if not self.items:
                raise ValueError("All examples became empty after tokenization; review max-length and dataset.")

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return {k: torch.tensor(v, dtype=torch.long) for k, v in self.items[index].items()}

    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.config.use_cache = False
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def collate(batch):
        # Keep prompt labels masked with -100 and pad labels independently.
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids, attention_masks, labels = [], [], []
        for item in batch:
            pad = max_len - item["input_ids"].shape[0]
            input_ids.append(torch.nn.functional.pad(item["input_ids"], (0, pad), value=tokenizer.pad_token_id))
            attention_masks.append(torch.nn.functional.pad(item["attention_mask"], (0, pad), value=0))
            labels.append(torch.nn.functional.pad(item["labels"], (0, pad), value=-100))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_masks),
            "labels": torch.stack(labels),
        }

    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to="none",
        fp16=bool(torch.cuda.is_available()),
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SupervisedDataset(train_rows),
        eval_dataset=SupervisedDataset(validation_rows),
        data_collator=collate,
    )
    result = trainer.train()
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    manifest = {
        "base_model": args.base_model,
        "adapter_type": "LoRA",
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_metrics": result.metrics,
        "warning": "Evaluate multilingual quality and safety before deployment.",
    }
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Adapter saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
