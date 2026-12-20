"""Default inference path for Chrissy's own randomly initialized model."""
from __future__ import annotations
import asyncio, json
from functools import lru_cache
from pathlib import Path
import torch
from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.language import language_instruction

class AIProviderError(RuntimeError):
    pass

@lru_cache(maxsize=2)
def _load_model(model_dir: str):
    from chrissy_model import ChrissyGPT
    root=Path(model_dir)
    checkpoint=root/"model.pt"
    config_file=root/"config.json"
    if not checkpoint.is_file() or not config_file.is_file():
        raise FileNotFoundError("Chrissy checkpoint is not installed")
    config=json.loads(config_file.read_text(encoding="utf-8"))
    model=ChrissyGPT(vocab_size=config["vocab_size"],width=config["width"],layers=config["layers"],heads=config["heads"],context=config["context"],dropout=config.get("dropout",0.1))
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model,config

def _generate(prompt: str, model_dir: str, max_new_tokens: int) -> str:
    import sys
    engine=str(Path(__file__).resolve().parents[4]/"ai-engine")
    if engine not in sys.path: sys.path.insert(0,engine)
    from chrissy_model import encode, decode
    model,config=_load_model(model_dir)
    ids=encode(prompt)[-config["context"]:]
    if not ids: ids=[256]
    generated=torch.tensor([ids],dtype=torch.long)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits=model(generated[:,-config["context"]:])[:,-1,:]
            logits[:,258]=-float("inf")
            logits[:,256]=-float("inf")
            logits=logits/0.8
            probs=torch.softmax(logits,dim=-1)
            next_id=int(torch.multinomial(probs,1).item())
            if next_id==257: break
            generated=torch.cat([generated,torch.tensor([[next_id]],dtype=torch.long)],dim=1)
    answer=decode(generated[0].tolist()[len(ids):]).strip()
    return answer

async def generate_reply(payload: ChatRequest, settings: Settings) -> tuple[str,str,bool]:
    """Use only ChrissyGPT. No pretrained or remote model is used as the core brain."""
    messages=[m.model_dump() for m in payload.messages]
    instruction=language_instruction(payload.language)
    latest=next((m["content"] for m in reversed(messages) if m["role"]=="user"),"")
    history="\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-20:])
    prompt=f"SYSTEM: You are Chrissy AI, a helpful multilingual assistant. {instruction}\n{history}\nASSISTANT:"
    try:
        answer=await asyncio.to_thread(_generate,prompt,settings.chrissy_model_path,settings.chrissy_max_new_tokens)
    except (FileNotFoundError, ImportError, RuntimeError, OSError, ValueError) as exc:
        return (
            "Chrissy's own model has not been trained or installed yet. The application and training pipeline are ready, but a real model checkpoint is required before Chrissy can generate independent answers.\n\n"
            f"Message received: {latest[:500]}",
            "chrissy-not-trained",
            True,
        )
    if not answer:
        raise AIProviderError("Chrissy model returned an empty response; train/evaluate the checkpoint before deployment.")
    return answer,"chrissygpt",False
