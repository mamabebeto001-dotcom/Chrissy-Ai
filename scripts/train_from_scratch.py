#!/usr/bin/env python3
"""Train ChrissyGPT from random initialization on reviewed UTF-8 text corpora."""
from __future__ import annotations
import argparse, hashlib, json, math, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ai-engine"))
SPECIAL={"bos":256,"eos":257,"pad":258,"vocab_size":259}

def load_text(paths):
    chunks=[]
    for name in paths:
        path=Path(name)
        if not path.is_file(): raise ValueError(f"Corpus file not found: {path}")
        value=path.read_text(encoding="utf-8").strip()
        if value: chunks.append(value)
    if not chunks: raise ValueError("Corpus is empty")
    return "\n\n".join(chunks)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",action="append",required=True,help="Reviewed UTF-8 .txt corpus; repeatable")
    ap.add_argument("--validation",action="append",required=True,help="Held-out UTF-8 .txt corpus; repeatable")
    ap.add_argument("--output",type=Path,default=ROOT/"models"/"chrissy-small")
    ap.add_argument("--epochs",type=int,default=1)
    ap.add_argument("--steps",type=int,default=0,help="Optional hard cap; 0 means full epochs")
    ap.add_argument("--context",type=int,default=256)
    ap.add_argument("--width",type=int,default=256)
    ap.add_argument("--layers",type=int,default=4)
    ap.add_argument("--heads",type=int,default=4)
    ap.add_argument("--batch-size",type=int,default=8)
    ap.add_argument("--learning-rate",type=float,default=3e-4)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    if min(args.epochs,args.context,args.width,args.layers,args.heads,args.batch_size)<=0 or args.learning_rate<=0:
        ap.error("Training dimensions, epochs and learning rate must be positive")
    try:
        import torch
        from chrissy_model import ChrissyGPT, encode
    except ImportError as exc:
        raise SystemExit("Install model dependencies: pip install -r backend/requirements-model.txt") from exc
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    train_text=load_text(args.train); val_text=load_text(args.validation)
    train_ids=torch.tensor([256,*encode(train_text),257],dtype=torch.long)
    val_ids=torch.tensor([256,*encode(val_text),257],dtype=torch.long)
    if len(train_ids)<args.context+2 or len(val_ids)<args.context+2:
        ap.error(f"Each split must contain at least {args.context+1} UTF-8 bytes.")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=ChrissyGPT(width=args.width,layers=args.layers,heads=args.heads,context=args.context).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate)
    def batch(source):
        starts=torch.randint(0,len(source)-args.context-1,(args.batch_size,))
        x=torch.stack([source[i:i+args.context] for i in starts]).to(device)
        y=torch.stack([source[i+1:i+args.context+1] for i in starts]).to(device)
        return x,y
    @torch.no_grad()
    def evaluate():
        model.eval(); losses=[]
        for _ in range(20):
            x,y=batch(val_ids); losses.append(torch.nn.functional.cross_entropy(model(x).reshape(-1,259),y.reshape(-1)).item())
        model.train(); return sum(losses)/len(losses)
    tokens_per_epoch=max(1,(len(train_ids)-args.context-1)//args.batch_size)
    total_steps=args.steps or tokens_per_epoch*args.epochs
    step=0; model.train()
    for epoch in range(args.epochs):
        for _ in range(tokens_per_epoch):
            x,y=batch(train_ids)
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,259),y.reshape(-1))
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            step+=1
            if step%50==0 or step==1:
                print(json.dumps({"step":step,"train_loss":round(loss.item(),4),"validation_loss":round(evaluate(),4),"device":str(device)}),flush=True)
            if args.steps and step>=args.steps: break
        if args.steps and step>=args.steps: break
    final_val=evaluate()
    args.output.mkdir(parents=True,exist_ok=True)
    config={"architecture":"ChrissyGPT","vocab_size":259,"tokenizer":"chrissy-byte-v1","width":args.width,"layers":args.layers,"heads":args.heads,"context":args.context,"dropout":0.1,"special_tokens":SPECIAL}
    torch.save({"model_state_dict":model.cpu().state_dict(),"config":config},args.output/"model.pt")
    (args.output/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (args.output/"tokenizer.json").write_text(json.dumps({"type":"utf8-byte","version":1,**SPECIAL},indent=2),encoding="utf-8")
    manifest={"model":"ChrissyGPT","initialization":"random; no pretrained checkpoint loaded","train_files":args.train,"validation_files":args.validation,"train_sha256":hashlib.sha256(train_text.encode()).hexdigest(),"validation_sha256":hashlib.sha256(val_text.encode()).hexdigest(),"train_bytes":len(train_ids),"validation_bytes":len(val_ids),"steps":step,"epochs_requested":args.epochs,"final_validation_loss":final_val,"device":str(device),"seed":args.seed,"warning":"A successful run is not evidence of useful language ability. Evaluate on a separately curated benchmark before deployment."}
    (args.output/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"saved_to":str(args.output),"validation_loss":final_val,"steps":step}))
if __name__=="__main__": main()
