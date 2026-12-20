"""Native ChrissyGPT checkpoint loader and byte-level autoregressive inference."""
from __future__ import annotations
import json
from pathlib import Path
from functools import lru_cache

MODEL_DIR=Path(__file__).resolve().parents[3]/"models"/"chrissy-small"

class NativeModelUnavailable(RuntimeError): pass

@lru_cache(maxsize=1)
def load_model():
    try:
        import torch
        from scripts.train_from_scratch import ChrissyGPT, ChrissyByteTokenizer
    except ImportError as exc:
        raise NativeModelUnavailable("Install the Chrissy model runtime dependency (PyTorch).") from exc
    config_path=MODEL_DIR/"config.json"; weights_path=MODEL_DIR/"model.pt"
    if not config_path.is_file() or not weights_path.is_file():
        raise NativeModelUnavailable("Chrissy's proprietary model has not been trained yet. Add a reviewed corpus and run the from-scratch training pipeline.")
    cfg=json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("pretrained_source") is not None or cfg.get("initialization")!="random_normal":
        raise NativeModelUnavailable("Checkpoint provenance does not match the native Chrissy model policy.")
    model=ChrissyGPT(cfg["width"],cfg["layers"],cfg["heads"],cfg["context"])
    state=torch.load(weights_path,map_location="cpu",weights_only=True)
    model.load_state_dict(state); model.eval()
    return model,ChrissyByteTokenizer(),cfg

def generate_native_reply(messages, max_new_tokens=180):
    import torch
    model,tokenizer,cfg=load_model()
    history=[]
    for item in messages:
        role=getattr(item,"role",None) or item.get("role")
        content=getattr(item,"content",None) or item.get("content","")
        if role in {"user","assistant","system"}: history.append(f"{role}: {content}")
    prompt="\n".join(history)+"\nassistant:"
    ids=tokenizer.encode(prompt)[:-1]
    ids=ids[-(cfg["context"]-1):]
    output=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits=model(output[:,-cfg["context"]:])[:,-1,:]
            logits[:,256]=-float("inf")
            next_id=int(torch.argmax(logits,dim=-1).item())
            if next_id==257: break
            output=torch.cat([output,torch.tensor([[next_id]],dtype=torch.long)],dim=1)
    generated=output[0].tolist()[len(ids):]
    answer=tokenizer.decode(generated).strip()
    if not answer: answer="Ndacyiga. Ongera ubaze ikibazo mu bundi buryo."
    return answer
