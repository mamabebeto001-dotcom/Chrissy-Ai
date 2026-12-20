"""Native ChrissyGPT checkpoint loader and byte-level autoregressive inference."""
from __future__ import annotations
import json,os
from pathlib import Path
from functools import lru_cache
DEFAULT_MODEL_DIR=Path(__file__).resolve().parents[3]/"models"/"chrissy-small"
MODEL_DIR=Path(os.getenv("CHRISSY_MODEL_PATH",str(DEFAULT_MODEL_DIR)))
if not MODEL_DIR.is_absolute(): MODEL_DIR=(Path(__file__).resolve().parents[3]/MODEL_DIR).resolve()
class NativeModelUnavailable(RuntimeError): pass

def _build_model(torch,cfg):
 from torch import nn
 class ChrissyGPT(nn.Module):
  def __init__(self):
   super().__init__(); width=cfg["width"]; context=cfg["context"]
   self.context=context; self.token=nn.Embedding(cfg["vocab_size"],width); self.position=nn.Embedding(context,width)
   layer=nn.TransformerEncoderLayer(width,cfg["heads"],4*width,dropout=.1,batch_first=True,norm_first=True,activation="gelu")
   self.transformer=nn.TransformerEncoder(layer,cfg["layers"],enable_nested_tensor=False)
   self.norm=nn.LayerNorm(width); self.head=nn.Linear(width,cfg["vocab_size"],bias=False); self.head.weight=self.token.weight
  def forward(self,x):
   t=x.shape[1]; pos=torch.arange(t,device=x.device)
   mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
   return self.head(self.norm(self.transformer(self.token(x)+self.position(pos)[None],mask=mask)))
 return ChrissyGPT()
class ChrissyByteTokenizer:
 def encode(self,text): return list(text.encode("utf-8"))+[257]
 def decode(self,ids): return bytes(i for i in ids if 0<=i<256).decode("utf-8",errors="replace")
@lru_cache(maxsize=1)
def load_model():
 try: import torch
 except ImportError as exc: raise NativeModelUnavailable("PyTorch is not installed. Install backend/requirements-training.txt to run the native model.") from exc
 model_dir=MODEL_DIR
 config_path=model_dir/"config.json"; weights_path=model_dir/"model.pt"
 if not config_path.is_file() or not weights_path.is_file(): raise NativeModelUnavailable("Chrissy's proprietary model has not been trained yet.")
 cfg=json.loads(config_path.read_text(encoding="utf-8"))
 if cfg.get("pretrained_source") is not None or cfg.get("initialization")!="random_normal": raise NativeModelUnavailable("Checkpoint provenance violates native Chrissy policy.")
 model=_build_model(torch,cfg); model.load_state_dict(torch.load(weights_path,map_location="cpu",weights_only=True)); model.eval()
 return model,ChrissyByteTokenizer(),cfg,torch
def generate_native_reply(messages,max_new_tokens=180):
 model,tokenizer,cfg,torch=load_model()
 history=[]
 for item in messages:
  role=getattr(item,"role",None) or item.get("role")
  content=getattr(item,"content",None) or item.get("content","")
  if role in {"user","assistant","system"}: history.append(f"{role}: {content}")
 prompt="\n".join(history)+"\nassistant:"
 ids=tokenizer.encode(prompt)[:-1]; ids=ids[-(cfg["context"]-1):]
 output=torch.tensor([ids],dtype=torch.long)
 with torch.inference_mode():
  for _ in range(max_new_tokens):
   logits=model(output[:,-cfg["context"]:])[:,-1,:]; logits[:,256]=-float("inf")
   token=int(torch.argmax(logits,dim=-1).item())
   if token==257: break
   output=torch.cat([output,torch.tensor([[token]],dtype=torch.long)],dim=1)
 answer=tokenizer.decode(output[0].tolist()[len(ids):]).strip()
 return answer or "Ndacyiga. Ongera ubaze ikibazo mu bundi buryo."
