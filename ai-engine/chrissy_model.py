"""ChrissyGPT architecture shared by training and inference; random-init only."""
from __future__ import annotations
import torch
from torch import nn

VOCAB_SIZE=258
PAD_ID=256
EOS_ID=257

def encode(text:str)->list[int]:
    return list(text.encode("utf-8"))
def decode(ids:list[int])->str:
    return bytes(i for i in ids if 0<=i<256).decode("utf-8",errors="replace")

class ChrissyGPT(nn.Module):
    def __init__(self,width:int=256,layers:int=4,heads:int=4,context:int=256):
        super().__init__()
        if width%heads: raise ValueError("width must be divisible by heads")
        self.context=context
        self.token=nn.Embedding(VOCAB_SIZE,width)
        self.position=nn.Embedding(context,width)
        block=nn.TransformerEncoderLayer(width,heads,4*width,dropout=.1,batch_first=True,norm_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,VOCAB_SIZE,bias=False)
        self.head.weight=self.token.weight
        self.apply(self._init_weights)
    @staticmethod
    def _init_weights(module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,mean=0.,std=.02)
            if isinstance(module,nn.Linear) and module.bias is not None: nn.init.zeros_(module.bias)
    def forward(self,ids:torch.Tensor)->torch.Tensor:
        if ids.size(1)>self.context: ids=ids[:,-self.context:]
        positions=torch.arange(ids.size(1),device=ids.device)
        mask=torch.triu(torch.ones(ids.size(1),ids.size(1),device=ids.device,dtype=torch.bool),diagonal=1)
        x=self.token(ids)+self.position(positions)[None]
        return self.head(self.norm(self.transformer(x,mask=mask)))
