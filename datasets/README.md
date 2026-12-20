# Chrissy AI datasets

This workspace supplies data for Chrissy's own model, trained from random
initialization. It is not a pretrained-model adapter workflow.

- `catalog.json`: candidate sources and license notes; review each before use.
- `samples/`: original demo examples for software smoke tests only.
- `raw/`, `processed/`: ignored corpus directories.
- `manifests/`: provenance, revision, license, checksum, language and split records.

## Data stages
1. **Foundation pretraining:** large, deduplicated, legally usable raw text with provenance.
2. **Instruction training:** reviewed prompt/response pairs for assistant behavior, safety and tools.
3. **Validation/test:** held-out data never mixed into training.
4. **Retrieval:** private files/reference docs; retrieval does not train model weights.

The current `train_from_scratch.py` consumes normalized prompt/response rows
and therefore implements a first supervised next-token training stage from
random initialization. It is not a full large-corpus foundation pretraining
pipeline. The five Kinyarwanda seed examples are tagged `demo` and excluded
from training. They are not enough to create a useful model. Do not relabel
them to bypass the split guard. Audit licenses, PII, duplicates, quality and
language balance before any GPU job.
