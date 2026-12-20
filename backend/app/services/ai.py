import asyncio
from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.language import language_instruction
from app.services.chrissy_runtime import NativeModelUnavailable,generate_native_reply
class AIProviderError(RuntimeError): pass
async def generate_reply(payload:ChatRequest,settings:Settings)->tuple[str,str,bool]:
 try:
  messages=list(payload.messages); instruction=language_instruction(payload.language)
  if messages and messages[0].role=="system": messages[0]=messages[0].model_copy(update={"content":messages[0].content+"\n\n"+instruction})
  else:
   from app.schemas.chat import ChatMessage
   messages.insert(0,ChatMessage(role="system",content=instruction))
  return await asyncio.to_thread(generate_native_reply,messages,settings.chrissy_max_new_tokens),"chrissy-native",False
 except NativeModelUnavailable as exc:
  latest=next((m.content for m in reversed(payload.messages) if m.role=="user"),"")
  return ("Chrissy AI demo mode: proprietary model yayo ntirarangiza training. "
          "Nta yindi model iri gukoreshwa mu mwanya wayo. Tegura licensed train/validation "
          "datasets, ukore training ya ChrissyGPT, hanyuma wongere ugerageze.\n\n"
          f"Ubutumwa bwawe: {latest[:800]}\nStatus: {exc}","chrissy-native-untrained",True)
