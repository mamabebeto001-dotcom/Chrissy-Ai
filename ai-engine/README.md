# AI Engine

The default intelligence path is the proprietary **ChrissyGPT** model trained from
random initialization in `scripts/train_from_scratch.py`. No third-party
pretrained model or tokenizer is loaded for chat. If the Chrissy checkpoint is
missing, the API reports an untrained/setup state instead of silently switching
to another model.

- `backend/app/services/chrissy_runtime.py`: native checkpoint loader/inference.
- `backend/app/services/ai.py`: language-aware orchestration using Chrissy only.
- `backend/app/services/knowledge.py`: lexical private-document retrieval.
- `backend/app/services/embeddings.py`: explicitly disabled until a proprietary
  Chrissy embedding encoder exists.
- `scripts/train_from_scratch.py`: random-init model, tokenizer, training and evaluation.
- `evaluation/`: future quality/safety benchmark harness.

External model/provider integrations may be added later as optional, explicit
connectors; they must never become the default brain or hidden fallback.
