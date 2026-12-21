#!/usr/bin/env python3
"""Supervised instruction training on top of a ChrissyGPT foundation checkpoint.

This stage continues Chrissy's own weights. It never downloads or imports a
third-party model/tokenizer. Input JSONL must use the normalized Chrissy schema.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, sys
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ai-engine"))
sys.path.insert(0,str(ROOT/"scripts"))
from chrissy_model import ChrissyGPT, encode, VOCAB_SIZE
from chrissy_data import read_records

class InstructionBlocks(Dataset):
    def __init__(self, rows, context):
        self.blocks=[]
        if context < 2:
            raise ValueError("Instruction context must be at least 2 tokens.")
        for row in rows:
            text=f"User ({row['language']}): {row['input']}\nChrissy: {row['target']}\n"
            # The shared byte encoder returns raw UTF-8 bytes; append one EOS
            # explicitly so each instruction example has a clear boundary.
            ids=encode(text)+[257]
            for start in range(0,len(ids)-1,context):
                block=ids[start:start+context+1]
                if len(block)>1:
                    # Fixed-length blocks keep DataLoader batching safe. PAD is
                    # masked in the loss below, so padding never becomes a target.
                    block=block+[256]*(context+1-len(block))
                    self.blocks.append(torch.tensor(block,dtype=torch.long))
        if not self.blocks: raise ValueError("Instruction dataset is too small to create token blocks.")
    def __len__(self): return len(self.blocks)
    def __getitem__(self,index):
        block=self.blocks[index]
        return block[:-1],block[1:]

def sha256(paths):
    digest=hashlib.sha256()
    for name in paths:
        with Path(name).open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",action="append",required=True,help="Normalized JSONL file; repeatable")
    parser.add_argument("--foundation",type=Path,required=True,help="Directory containing Chrissy config.json and model.pt")
    parser.add_argument("--output",type=Path,default=ROOT/"models/chrissy-small")
    parser.add_argument("--epochs",type=int,default=1)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--learning-rate",type=float,default=5e-5)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if (args.epochs<1 or args.batch_size<1 or not math.isfinite(args.learning_rate)
        or args.learning_rate<=0):
        parser.error("epochs and batch-size must be positive; learning-rate must be finite and positive")
    cfg_path=args.foundation/"config.json"; weights_path=args.foundation/"model.pt"
    tokenizer_path=args.foundation/"tokenizer.json"
    if not cfg_path.is_file() or not weights_path.is_file() or not tokenizer_path.is_file():
        parser.error("Foundation checkpoint must contain config.json, model.pt and tokenizer.json")
    if weights_path.stat().st_size > 512 * 1024 * 1024:
        parser.error("Foundation checkpoint exceeds the 512 MiB safety limit")
    cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
    limits={"width":1024,"layers":24,"heads":16,"context":4096}
    if (cfg.get("architecture")!="ChrissyGPT" or cfg.get("initialization")!="random_normal"
        or cfg.get("pretrained_source") is not None or cfg.get("tokenizer")!="chrissy_utf8_byte_v1"
        or cfg.get("vocab_size")!=VOCAB_SIZE):
        parser.error("Foundation checkpoint is not verified ChrissyGPT from-scratch format")
    dims={}
    for key,maximum in limits.items():
        value=cfg.get(key)
        if isinstance(value,bool) or not isinstance(value,int) or value<1 or value>maximum:
            parser.error(f"Foundation {key} must be an integer between 1 and {maximum}")
        dims[key]=value
    if dims["width"] % dims["heads"]:
        parser.error("Foundation width must be divisible by heads")
    estimated=12*dims["layers"]*dims["width"]**2+2*dims["width"]*VOCAB_SIZE+dims["context"]*dims["width"]
    if estimated>100_000_000:
        parser.error("Foundation checkpoint exceeds the 100M parameter safety budget")
    tokenizer_meta=json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if (not isinstance(tokenizer_meta,dict) or tokenizer_meta.get("type")!="chrissy_utf8_byte_v1"
        or tokenizer_meta.get("vocab_size")!=VOCAB_SIZE):
        parser.error("Foundation tokenizer metadata is invalid or incompatible")
    train_rows,val_rows=read_records(args.data)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=ChrissyGPT(width=cfg["width"],layers=cfg["layers"],heads=cfg["heads"],context=cfg["context"])
    state=torch.load(weights_path,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    model.to(device)
    train=DataLoader(InstructionBlocks(train_rows,cfg["context"]),batch_size=args.batch_size,shuffle=True)
    valid=DataLoader(InstructionBlocks(val_rows,cfg["context"]),batch_size=args.batch_size)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.01)
    @torch.no_grad()
    def evaluate():
        model.eval(); total=count=0
        for x,y in valid:
            x,y=x.to(device),y.to(device)
            loss=nn.functional.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=256)
            valid_tokens=int((y != 256).sum().item())
            total+=loss.item()*valid_tokens; count+=valid_tokens
        model.train()
        return total/max(count,1)
    history=[]
    for epoch in range(args.epochs):
        model.train(); total=count=0
        for x,y in train:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=256)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            valid_tokens=int((y != 256).sum().item())
            total+=loss.item()*valid_tokens; count+=valid_tokens
        val=evaluate()
        row={"epoch":epoch+1,"train_loss":total/max(count,1),"validation_loss":val,
             "validation_perplexity":math.exp(min(val,20))}
        history.append(row); print(json.dumps(row),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.save(model.cpu().state_dict(),args.output/"model.pt")
    (args.output/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    (args.output/"tokenizer.json").write_text(json.dumps({
        "type":"chrissy_utf8_byte_v1","vocab_size":VOCAB_SIZE,"pad_id":256,"eos_id":257
    },indent=2),encoding="utf-8")
    manifest={"stage":"supervised_instruction_training","from_scratch_lineage":True,
      "foundation_checkpoint":str(args.foundation),"pretrained_source":None,
      "train_records":len(train_rows),"validation_records":len(val_rows),
      "dataset_sha256":sha256(args.data),"epochs":args.epochs,"seed":args.seed,
      "device":str(device),"history":history,
      "warning":"Instruction tuning does not establish broad language competence; evaluate independently."}
    (args.output/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"ChrissyGPT instruction checkpoint saved: {args.output}",flush=True)

if __name__=="__main__": main()
