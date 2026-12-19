import httpx
from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.language import language_instruction


class AIProviderError(RuntimeError):
    pass


async def generate_reply(payload: ChatRequest, settings: Settings) -> tuple[str, str, bool]:
    """Use a configured OpenAI-compatible provider, or return an honest demo response."""
    if not (settings.ai_base_url and settings.ai_api_key and settings.ai_model):
        latest = next((m.content for m in reversed(payload.messages) if m.role == "user"), "")
        return (
            "Chrissy AI demo mode: I received your message, but no AI provider is configured yet. "
            "Set AI_BASE_URL, AI_API_KEY, and AI_MODEL in the backend environment to enable model responses.\n\n"
            f"Your message: {latest[:1200]}",
            "local-demo",
            True,
        )

    system_instruction = language_instruction(payload.language)
    messages = [m.model_dump() for m in payload.messages]
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] += "\n\n" + system_instruction
    else:
        messages.insert(0, {"role": "system", "content": system_instruction})

    url = settings.ai_base_url.rstrip("/") + "/chat/completions"
    body = {"model": settings.ai_model, "messages": messages, "temperature": 0.4}
    headers = {"Authorization": f"Bearer {settings.ai_api_key}"}
    try:
        async with httpx.AsyncClient(timeout=settings.ai_timeout_seconds) as client:
            response = await client.post(url, json=body, headers=headers)
            response.raise_for_status()
            data = response.json()
            answer = data["choices"][0]["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Provider returned an empty response")
            return answer.strip(), settings.ai_model, False
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise AIProviderError("The configured AI provider could not complete the request.") from exc
