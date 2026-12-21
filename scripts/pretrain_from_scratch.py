#!/usr/bin/env python3
"""Foundation pretraining of ChrissyGPT from random weights on licensed raw text."""
from __future__ import annotations
import argparse,hashlib,json,math,random,sys
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ai-engine"))
from chrissy_model import ChrissyGPT,encode,VOCAB_SIZE

MAX_MODEL_PARAMETERS=100_000_000

def validate_training_config(context,width,layers,heads,learning_rate,epochs,batch_size):
    limits={"context":4096,"width":1024,"layers":24,"heads":16}
    values={"context":context,"width":width,"layers":layers,"heads":heads}
    for key,maximum in limits.items():
        value=values[key]
        minimum=32 if key=="context" else 1
        if isinstance(value,bool) or not isinstance(value,int) or value<minimum or value>maximum:
            raise ValueError(f"{key} must be an integer between {minimum} and {maximum}")
    if width%heads:
        raise ValueError("width must be divisible by heads")
    if not isinstance(learning_rate,(int,float)) or not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(epochs,bool) or not isinstance(epochs,int) or epochs<1:
        raise ValueError("epochs must be a positive integer")
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<1:
        raise ValueError("batch_size must be a positive integer")
    estimated=12*layers*width*width+2*width*VOCAB_SIZE+context*width
    if estimated>MAX_MODEL_PARAMETERS:
        raise ValueError("model exceeds the 100M parameter runtime safety budget")
    return estimated

class Windows(Dataset):
    def __init__(self,paths,context):
        pieces=[]
        for item in paths:
            p=Path(item)
            if not p.is_file(): raise ValueError(f"Missing corpus: {p}")
            value=p.read_text(encoding="utf-8").strip()
            if value: pieces.append(value)
        if not pieces: raise ValueError("No non-empty UTF-8 corpus files supplied")
        self.ids=torch.tensor([*encode("\n\n".join(pieces)),257],dtype=torch.long)
        if len(self.ids)<context+2: raise ValueError(f"Each split needs at least {context+1} bytes")
        self.context=context
    def __len__(self): return max(0,(len(self.ids)-1)//self.context)
    def __getitem__(self,index):
        start=index*self.context
        x=self.ids[start:start+self.context]; return x,self.ids[start+1:start+self.context+1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",action="append",required=True); p.add_argument("--validation",action="append",required=True)
    p.add_argument("--output",type=Path,default=ROOT/"models/chrissy-small")
    p.add_argument("--epochs",type=int,default=1); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--context",type=int,default=256); p.add_argument("--width",type=int,default=256)
    p.add_argument("--layers",type=int,default=4); p.add_argument("--heads",type=int,default=4)
    p.add_argument("--learning-rate",type=float,default=3e-4); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    try:
        validate_training_config(a.context,a.width,a.layers,a.heads,a.learning_rate,a.epochs,a.batch_size)
    except ValueError as exc:
        p.error(str(exc))
    random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train=DataLoader(Windows(a.train,a.context),batch_size=a.batch_size,shuffle=True,drop_last=True)
    validation_data=Windows(a.validation,a.context)
    valid=DataLoader(validation_data,batch_size=a.batch_size)
    if not len(train): p.error("Training corpus is too small for one full batch")
    if not len(validation_data): p.error("Validation corpus is too small for one complete context window; refusing to report a misleading validation loss")
    model=ChrissyGPT(width=a.width,layers=a.layers,heads=a.heads,context=a.context).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=.1)
    @torch.no_grad()
    def evaluate():
        model.eval(); total=count=0
        for x,y in valid:
            x,y=x.to(device),y.to(device)
            loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1))
            total+=loss.item()*y.numel(); count+=y.numel()
        model.train(); return total/max(count,1)
    history=[]
    for epoch in range(a.epochs):
        model.train(); total=count=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=loss.item()*y.numel(); count+=y.numel()
        val=evaluate(); row={"epoch":epoch+1,"train_loss":total/max(count,1),"validation_loss":val,"validation_perplexity":math.exp(min(val,20))}
        history.append(row); print(json.dumps(row),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    cfg={"architecture":"ChrissyGPT","initialization":"random_normal","pretrained_source":None,"tokenizer":"chrissy_utf8_byte_v1","vocab_size":VOCAB_SIZE,"width":a.width,"layers":a.layers,"heads":a.heads,"context":a.context}
    torch.save(model.cpu().state_dict(),a.output/"model.pt")
    (a.output/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    (a.output/"tokenizer.json").write_text(json.dumps({"type":"chrissy_utf8_byte_v1","vocab_size":VOCAB_SIZE,"pad_id":256,"eos_id":257},indent=2),encoding="utf-8")
    def digest(paths):
        h=hashlib.sha256()
        for path in paths: h.update(Path(path).read_bytes())
        return h.hexdigest()
    manifest={"stage":"foundation_pretraining","from_scratch":True,"pretrained_source":None,"train_files":a.train,"validation_files":a.validation,"train_sha256":digest(a.train),"validation_sha256":digest(a.validation),"history":history,"device":str(device),"seed":a.seed,"warning":"A small run does not create a ChatGPT-equivalent assistant. Continue with large-scale data, instruction training and independent evaluation."}
    (a.output/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"ChrissyGPT foundation checkpoint saved: {a.output}",flush=True)
if __name__=="__main__": main()
