from urllib.parse import urlparse

import httpx
from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.language import language_instruction


class AIProviderError(RuntimeError):
    pass


def _validate_provider_url(base_url: str, private_mode: bool) -> None:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AIProviderError("AI_BASE_URL must be a valid HTTP(S) URL.")
    if private_mode and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise AIProviderError(
            "Private AI mode is enabled. Configure a model server on this device "
            "(for example Ollama at http://127.0.0.1:11434/v1), or explicitly disable "
            "PRIVATE_AI_MODE if you choose to send prompts to a remote provider."
        )


async def generate_reply(payload: ChatRequest, settings: Settings) -> tuple[str, str, bool]:
    """Call an OpenAI-compatible model endpoint; private mode restricts it to loopback."""
    if not (settings.ai_base_url and settings.ai_model):
        latest = next((m.content for m in reversed(payload.messages) if m.role == "user"), "")
        return (
            "Chrissy AI is ready, but its model server is not configured. Install/start "
            "Ollama (or another local OpenAI-compatible server), then set AI_BASE_URL "
            "and AI_MODEL in the backend environment.\n\n"
            f"Your message: {latest[:1200]}",
            "local-demo",
            True,
        )

    _validate_provider_url(settings.ai_base_url, settings.private_ai_mode)
    system_instruction = language_instruction(payload.language)
    messages = [m.model_dump() for m in payload.messages]
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] += "\n\n" + system_instruction
    else:
        messages.insert(0, {"role": "system", "content": system_instruction})

    url = settings.ai_base_url.rstrip("/") + "/chat/completions"
    body = {"model": settings.ai_model, "messages": messages, "temperature": 0.4}
    headers = {"Authorization": f"Bearer {settings.ai_api_key}"} if settings.ai_api_key else {}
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
        raise AIProviderError("The configured AI model server could not complete the request.") from exc
