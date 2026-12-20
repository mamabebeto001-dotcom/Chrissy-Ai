from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.ai import generate_reply
import asyncio
def test_private_mode_is_enabled_by_default():
 assert Settings().private_ai_mode is True
def test_external_provider_settings_are_not_part_of_native_core():
 settings=Settings()
 assert not hasattr(settings,"ai_base_url")
 assert not hasattr(settings,"ai_model")
def test_untrained_native_model_does_not_fallback_to_third_party():
 answer,model,demo=asyncio.run(generate_reply(ChatRequest(messages=[{"role":"user","content":"Muraho"}]),Settings()))
 assert model=="chrissy-native-untrained"
 assert demo is True
 assert "ntirarangiza training" in answer
