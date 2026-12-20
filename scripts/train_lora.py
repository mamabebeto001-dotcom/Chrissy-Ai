#!/usr/bin/env python3
"""Backward-compatible entry point; delegates to Chrissy's from-scratch trainer.

Despite the historical filename, this script does not use LoRA or any
pretrained third-party model.
"""
from train_from_scratch import main

if __name__ == "__main__":
    raise SystemExit(main())
