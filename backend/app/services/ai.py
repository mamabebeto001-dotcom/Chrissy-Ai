"""Default inference path for Chrissy's own randomly initialized model."""
from __future__ import annotations
import asyncio,json,sys
from functools import lru_cache
from pathlib import Path
from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.language import language_instruction

class AIProviderError(RuntimeError):
    pass

@lru_cache(maxsize=2)
def _load_model(model_dir:str):
    import torch
    engine=str(Path(__file__).resolve().parents[3]/"ai-engine")
    if engine not in sys.path: sys.path.insert(0,engine)
    from chrissy_model import ChrissyGPT
    root=Path(model_dir)
    checkpoint=root/"model.pt"; config_file=root/"config.json"
    if not checkpoint.is_file() or not config_file.is_file():
        raise FileNotFoundError("Chrissy checkpoint is not installed")
    config=json.loads(config_file.read_text(encoding="utf-8"))
    model=ChrissyGPT(width=config["width"],layers=config["layers"],heads=config["heads"],context=config["context"])
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    # Training exports the best model's raw state_dict, not a third-party checkpoint.
    model.load_state_dict(state)
    model.eval()
    return model,config

def _generate(prompt:str,model_dir:str,max_new_tokens:int)->str:
    import torch
    engine=str(Path(__file__).resolve().parents[3]/"ai-engine")
    if engine not in sys.path: sys.path.insert(0,engine)
    from chrissy_model import encode,decode,EOS_ID,PAD_ID
    model,config=_load_model(model_dir)
    ids=encode(prompt)[-config["context"]:]
    generated=torch.tensor([ids or [EOS_ID]],dtype=torch.long)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits=model(generated[:,-config["context"]:])[:,-1,:]
            logits[:,PAD_ID]=-float("inf")
            logits=logits/0.8
            probs=torch.softmax(logits,dim=-1)
            next_id=int(torch.multinomial(probs,1).item())
            if next_id==EOS_ID: break
            generated=torch.cat([generated,torch.tensor([[next_id]],dtype=torch.long)],dim=1)
    return decode(generated[0].tolist()[len(ids):]).strip()

async def generate_reply(payload:ChatRequest,settings:Settings)->tuple[str,str,bool]:
    """Use only ChrissyGPT. No pretrained or remote model is used as the core brain."""
    messages=[m.model_dump() for m in payload.messages]
    instruction=language_instruction(payload.language)
    latest=next((m["content"] for m in reversed(messages) if m["role"]=="user"),"")
    history="\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-20:])
    prompt=f"SYSTEM: You are Chrissy AI, a helpful multilingual assistant. {instruction}\n{history}\nASSISTANT:"
    try:
        answer=await asyncio.to_thread(_generate,prompt,settings.chrissy_model_path,settings.chrissy_max_new_tokens)
    except (FileNotFoundError,ImportError,RuntimeError,OSError,ValueError,KeyError) as exc:
        return ("Chrissy's own model has not been trained or installed yet. The application and from-scratch training pipeline are ready, but a real Chrissy checkpoint is required before independent answers can be generated.\n\nMessage received: "+latest[:500],"chrissy-not-trained",True)
    if not answer: raise AIProviderError("ChrissyGPT returned an empty response; evaluate the checkpoint before deployment.")
    return answer,"chrissygpt",False
