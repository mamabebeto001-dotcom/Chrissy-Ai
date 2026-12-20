# Local models

Model weights are not committed to Git. Keep them in the ignored `models/weights/` directory or the model runtime's own local storage.

Recommended roles (choose a model based on available RAM/VRAM and benchmark it locally):
- General chat and reasoning: a capable instruction-tuned Qwen or Llama family model.
- Coding: a code-specialized Qwen Coder or DeepSeek Coder family model.
- Embeddings: a multilingual embedding model that supports Kinyarwanda where possible.
- Reranking: a multilingual cross-encoder reranker.
- Speech recognition: a multilingual ASR model such as Whisper; validate target-language accuracy before deployment.

The application uses an OpenAI-compatible local endpoint. Keep model selection configurable; do not hard-code one model into application logic. Check model licenses and hardware requirements before downloading.
