from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.ai import generate_reply
import asyncio

def test_private_mode_is_enabled_by_default():
    assert Settings().private_ai_mode is True

def test_no_external_model_configuration_is_exposed():
    settings=Settings()
    assert not hasattr(settings,"ai_base_url")
    assert not hasattr(settings,"ai_model")

def test_untrained_native_model_does_not_fallback_to_third_party():
    settings=Settings(chrissy_model_path="/path/that/does/not/exist")
    payload=ChatRequest(messages=[{"role":"user","content":"Muraho"}])
    answer,model,demo=asyncio.run(generate_reply(payload,settings))
    assert model=="chrissy-not-trained"
    assert demo is True
    assert "Chrissy's own model" in answer
