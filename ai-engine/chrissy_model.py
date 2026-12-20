"""Chrissy's original decoder-only Transformer, initialized from random weights."""
from __future__ import annotations
import math
import torch
from torch import nn

class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        mask = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
        result, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return self.dropout(result)

class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width), nn.Dropout(dropout))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class ChrissyGPT(nn.Module):
    """Small GPT-style language model; vocab is UTF-8 bytes plus three special IDs."""
    def __init__(self, vocab_size: int = 259, width: int = 256, layers: int = 4,
                 heads: int = 4, context: int = 512, dropout: float = 0.1):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.context = context
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*[Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.token.weight
        self.apply(self._init)
    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.size(1) > self.context:
            ids = ids[:, -self.context:]
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)[None, :, :]
        return self.lm_head(self.norm(self.blocks(x)))

def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))

def decode(ids: list[int]) -> str:
    return bytes([i for i in ids if 0 <= i <= 255]).decode("utf-8", errors="replace")
