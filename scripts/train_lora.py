#!/usr/bin/env python3
"""Train the proprietary Chrissy decoder-only Transformer from random initialization.

No pretrained weights, external tokenizer, model hub checkpoint, or adapter is used.
Input JSONL rows use the project schema; only train/validation splits are consumed.
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 258  # all UTF-8 bytes plus PAD and EOS
PAD, EOS = 256, 257
REQUIRED = {"id", "source", "task", "language", "input", "target", "split"}

class ByteTokenizer:
    """Deterministic UTF-8 byte tokenizer; no downloaded vocabulary."""
    vocab_size = VOCAB_SIZE
    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        return ids + ([EOS] if add_eos else [])
    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"type":"chrissy_utf8_byte_v1","vocab_size":VOCAB_SIZE,"pad_id":PAD,"eos_id":EOS}, indent=2), encoding="utf-8")

def read_records(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows=[]; seen=set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for n,line in enumerate(stream,1):
                if not line.strip(): continue
                row=json.loads(line)
                if not isinstance(row,dict) or not REQUIRED.issubset(row):
                    raise ValueError(f"{path}:{n}: missing normalized dataset fields")
                if row["split"] not in {"train","validation"}: continue
                for key in ("id","input","target","language"):
                    if not isinstance(row[key],str) or not row[key].strip(): raise ValueError(f"{path}:{n}: invalid {key}")
                if row["id"] in seen: raise ValueError(f"Duplicate record id: {row['id']}")
                seen.add(row["id"]); rows.append(row)
    train=[r for r in rows if r["split"]=="train"]; val=[r for r in rows if r["split"]=="validation"]
    if not train or not val: raise ValueError("Require separate non-empty train and validation splits; demo/test are excluded.")
    return train,val

class Blocks(Dataset):
    def __init__(self, rows, tokenizer, context):
        tokens=[]
        for r in rows:
            text=f"User ({r['language']}): {r['input']}\nChrissy: {r['target']}\n"
            tokens.extend(tokenizer.encode(text))
        self.blocks=[torch.tensor(tokens[i:i+context+1],dtype=torch.long) for i in range(0,len(tokens)-1,context)]
        self.blocks=[x for x in self.blocks if len(x)>=2]
        if not self.blocks: raise ValueError("Not enough token data to create a training block.")
    def __len__(self): return len(self.blocks)
    def __getitem__(self,i):
        x=self.blocks[i]
        return x[:-1],x[1:]

class ChrissyGPT(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, width=256, layers=4, heads=4, context=512, dropout=.1):
        super().__init__()
        self.context=context
        self.token=nn.Embedding(vocab_size,width)
        self.position=nn.Embedding(context,width)
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=heads,dim_feedforward=4*width,dropout=dropout,batch_first=True,norm_first=True,activation="gelu")
        self.blocks=nn.TransformerEncoder(layer,num_layers=layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width)
        self.lm_head=nn.Linear(width,vocab_size,bias=False)
        self.lm_head.weight=self.token.weight
        self.apply(self._init)
    @staticmethod
    def _init(module):
        if isinstance(module,nn.Linear): nn.init.normal_(module.weight,mean=0.0,std=.02); 
        if isinstance(module,nn.Linear) and module.bias is not None: nn.init.zeros_(module.bias)
        if isinstance(module,nn.Embedding): nn.init.normal_(module.weight,mean=0.0,std=.02)
    def forward(self,ids):
        b,t=ids.shape
        if t>self.context: raise ValueError("Sequence exceeds model context length")
        pos=torch.arange(t,device=ids.device)
        x=self.token(ids)+self.position(pos)[None,:,:]
        mask=torch.triu(torch.ones(t,t,device=ids.device,dtype=torch.bool),diagonal=1)
        x=self.blocks(x,mask=mask)
        return self.lm_head(self.norm(x))

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); total=0.; count=0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        loss=nn.functional.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1))
        total+=loss.item()*y.numel(); count+=y.numel()
    model.train()
    return total/max(count,1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",action="append",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"models"/"chrissy-small")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--layers",type=int,default=4)
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.context<32 or a.width%a.heads: p.error("Invalid model/training dimensions")
    train_rows,val_rows=read_records(a.data)
    random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok=ByteTokenizer()
    train=DataLoader(Blocks(train_rows,tok,a.context),batch_size=a.batch_size,shuffle=True)
    val=DataLoader(Blocks(val_rows,tok,a.context),batch_size=a.batch_size)
    cfg={"architecture":"ChrissyGPT","initialization":"random_normal","pretrained_source":None,"tokenizer":"chrissy_utf8_byte_v1","vocab_size":VOCAB_SIZE,"width":a.width,"layers":a.layers,"heads":a.heads,"context":a.context,"dropout":0.1}
    model=ChrissyGPT(width=a.width,layers=a.layers,heads=a.heads,context=a.context).to(device)
    a.output.mkdir(parents=True,exist_ok=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=.1)
    start=0
    checkpoint=a.output/"checkpoint.pt"
    if a.resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state["config"]!=cfg: raise ValueError("Checkpoint architecture differs from requested configuration")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); start=state["epoch"]
    best=float("inf"); history=[]
    for epoch in range(start,a.epochs):
        model.train(); total=0.; count=0
        for x,y in train:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=nn.functional.cross_entropy(logits.reshape(-1,VOCAB_SIZE),y.reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            total+=loss.item()*y.numel(); count+=y.numel()
        val_loss=evaluate(model,val,device)
        row={"epoch":epoch+1,"train_loss":total/max(count,1),"validation_loss":val_loss,"validation_perplexity":math.exp(min(val_loss,20))}
        history.append(row); print(json.dumps(row),flush=True)
        torch.save({"epoch":epoch+1,"config":cfg,"model":model.state_dict(),"optimizer":optimizer.state_dict()},checkpoint)
        if val_loss<best:
            best=val_loss; torch.save(model.state_dict(),a.output/"model.pt")
    (a.output/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    tok.save(a.output/"tokenizer.json")
    manifest={"model":"ChrissyGPT","from_scratch":True,"pretrained_model":None,"train_records":len(train_rows),"validation_records":len(val_rows),"epochs_completed":a.epochs,"seed":a.seed,"device":str(device),"history":history,"best_validation_loss":best,"warning":"A successful run proves pipeline execution, not production-level language capability."}
    (a.output/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Chrissy model checkpoint saved: {a.output}",flush=True)
if __name__=="__main__": main()
