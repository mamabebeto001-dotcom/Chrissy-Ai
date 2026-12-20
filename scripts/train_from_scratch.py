#!/usr/bin/env python3
"""Train ChrissyGPT from random initialization; no pretrained model/tokenizer."""
from __future__ import annotations
import argparse,json,math,random
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

ROOT=Path(__file__).resolve().parents[1]
VOCAB=258
PAD,EOS=256,257
FIELDS={"id","source","task","language","input","target","split"}

class ChrissyByteTokenizer:
    vocab_size=VOCAB
    def encode(self,text): return list(text.encode("utf-8"))+[EOS]
    def decode(self,ids): return bytes(i for i in ids if 0<=i<256).decode("utf-8",errors="replace")
    def save(self,path): path.write_text(json.dumps({"type":"chrissy_utf8_byte_v1","vocab_size":VOCAB,"pad_id":PAD,"eos_id":EOS},indent=2),encoding="utf-8")

def load_rows(paths):
    rows=[]; seen=set()
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if not line.strip(): continue
                row=json.loads(line)
                if not isinstance(row,dict) or not FIELDS.issubset(row): raise ValueError(f"{path}:{n}: missing fields")
                if row["split"] not in {"train","validation"}: continue
                if any(not isinstance(row[k],str) or not row[k].strip() for k in ("id","input","target","language")): raise ValueError(f"{path}:{n}: invalid required value")
                if row["id"] in seen: raise ValueError(f"Duplicate record id: {row['id']}")
                seen.add(row["id"]); rows.append(row)
    tr=[r for r in rows if r["split"]=="train"]; va=[r for r in rows if r["split"]=="validation"]
    if not tr or not va: raise ValueError("Need separate train and validation rows; demo/test are excluded.")
    return tr,va

class TokenBlocks(Dataset):
    def __init__(self,rows,tok,context):
        ids=[]
        for r in rows: ids.extend(tok.encode(f"User ({r['language']}): {r['input']}\nChrissy: {r['target']}\n"))
        self.blocks=[torch.tensor(ids[i:i+context+1],dtype=torch.long) for i in range(0,len(ids)-1,context)]
        self.blocks=[x for x in self.blocks if len(x)>1]
        if not self.blocks: raise ValueError("Dataset too small to make a token block.")
    def __len__(self): return len(self.blocks)
    def __getitem__(self,i): return self.blocks[i][:-1],self.blocks[i][1:]

class ChrissyGPT(nn.Module):
    def __init__(self,width=256,layers=4,heads=4,context=256):
        super().__init__(); self.context=context
        self.token=nn.Embedding(VOCAB,width); self.position=nn.Embedding(context,width)
        block=nn.TransformerEncoderLayer(width,heads,4*width,dropout=.1,batch_first=True,norm_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width); self.head=nn.Linear(width,VOCAB,bias=False); self.head.weight=self.token.weight
        self.apply(self.init_weights)
    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,mean=0.,std=.02)
        if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,x):
        b,t=x.shape
        if t>self.context: raise ValueError("Input exceeds context")
        p=torch.arange(t,device=x.device)
        mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        return self.head(self.norm(self.transformer(self.token(x)+self.position(p)[None],mask=mask)))

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); total=count=0
    for x,y in loader:
        x,y=x.to(device),y.to(device); loss=nn.functional.cross_entropy(model(x).flatten(0,1),y.reshape(-1))
        total+=loss.item()*y.numel(); count+=y.numel()
    model.train(); return total/max(count,1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",action="append",type=Path,required=True); p.add_argument("--output",type=Path,default=ROOT/"models/chrissy-small")
    p.add_argument("--epochs",type=int,default=3); p.add_argument("--learning-rate",type=float,default=3e-4); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--context",type=int,default=256); p.add_argument("--width",type=int,default=256); p.add_argument("--layers",type=int,default=4); p.add_argument("--heads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--resume",action="store_true"); a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.context<32 or a.width%a.heads: p.error("Invalid training/model dimensions")
    train_rows,val_rows=load_rows(a.data); random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); tok=ChrissyByteTokenizer()
    train=DataLoader(TokenBlocks(train_rows,tok,a.context),batch_size=a.batch_size,shuffle=True)
    val=DataLoader(TokenBlocks(val_rows,tok,a.context),batch_size=a.batch_size)
    cfg={"architecture":"ChrissyGPT","initialization":"random_normal","pretrained_source":None,"tokenizer":"chrissy_utf8_byte_v1","vocab_size":VOCAB,"width":a.width,"layers":a.layers,"heads":a.heads,"context":a.context}
    model=ChrissyGPT(a.width,a.layers,a.heads,a.context).to(device); a.output.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=.1); start=0; checkpoint=a.output/"checkpoint.pt"
    if a.resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state["config"]!=cfg: raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); start=state["epoch"]
    best=float("inf"); history=[]
    for epoch in range(start,a.epochs):
        model.train(); total=count=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x).reshape(-1,VOCAB),y.reshape(-1)); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=loss.item()*y.numel(); count+=y.numel()
        vl=evaluate(model,val,device); item={"epoch":epoch+1,"train_loss":total/max(count,1),"validation_loss":vl,"validation_perplexity":math.exp(min(vl,20))}
        history.append(item); print(json.dumps(item),flush=True)
        torch.save({"epoch":epoch+1,"config":cfg,"model":model.state_dict(),"optimizer":opt.state_dict()},checkpoint)
        if vl<best: best=vl; torch.save(model.state_dict(),a.output/"model.pt")
    (a.output/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8"); tok.save(a.output/"tokenizer.json")
    manifest={"model":"ChrissyGPT","from_scratch":True,"pretrained_model":None,"train_records":len(train_rows),"validation_records":len(val_rows),"epochs_requested":a.epochs,"seed":a.seed,"device":str(device),"history":history,"best_validation_loss":best,"warning":"A pipeline run is not proof of production-quality language capability."}
    (a.output/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"ChrissyGPT checkpoint saved in {a.output}",flush=True)
if __name__=="__main__": main()
