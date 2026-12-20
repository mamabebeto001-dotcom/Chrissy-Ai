# Chrissy AI datasets

This is a dataset workspace, not a dump of third-party corpora.

- `catalog.json`: curated candidates, tasks, language scope and license notes.
- `samples/`: original project-authored examples for smoke tests.
- `raw/<key>/`: downloaded sources (ignored by Git).
- `processed/<key>/`: normalized, deduplicated and split data (ignored).
- `manifests/`: provenance, source revision, license and checksum records.
- `schemas/record.schema.json`: normalized JSONL contract.

Chrissy AI is not trained from scratch. Its primary knowledge path is local retrieval (RAG): user-owned files and approved collections are parsed, chunked, embedded locally, indexed, retrieved and cited. Public datasets are optional for evaluation or later fine-tuning of open models.

Never mix train and evaluation splits. Keep benchmark test data out of training. Review each current dataset card and license; terms can change. Gated datasets require a human to accept terms. Do not commit third-party corpus payloads or model weights.

```bash
pip install -r backend/requirements.txt
python scripts/dataset_manager.py list
python scripts/dataset_manager.py download gsm8k
python scripts/dataset_manager.py validate datasets/samples/kinyarwanda_seed.jsonl
```

The downloader fetches only one selected catalog entry. It does not fetch every dataset. Large corpora such as FLEURS should be selected by language/config with the Hugging Face datasets library rather than mirrored wholesale.
