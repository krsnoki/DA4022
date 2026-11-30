# Dataset card: C4 (en) calibration windows

- **Dataset ID:** `text.c4.calibration`
- **Source URL / version:** https://huggingface.co/datasets/allenai/c4, file `en/c4-validation.00000-of-00008.json.gz`, revision `1588ec454efa1a09f29cd18ddd04fe05fc8653a2`
- **License/access terms:** ODC-BY (Hugging Face dataset tag); not gated
- **Modality/task:** text / calibration for Wanda pruning
- **Role:** calibration
- **Split:** validation, shard 0 of 8
- **Number of examples:** 128 random windows of 2,048 tokens (262,144 tokens)
- **Fields/labels:** `text`; no labels
- **Preprocessing ID/version:** a random document is tokenized with the backbone's tokenizer and, if longer than 2,048 tokens, one 2,048-token window at a random offset is taken (Python `random`, seeded)
- **Tokenizer/processor revision:** the backbone's revision (`Backbones/registry.yaml`)
- **Seed/sampling strategy:** seed 0
- **Cache/download location:** `/data/datasets/c4/` on the project cluster (not committed)

## Loader contract

No loader code is added: these windows were used only to make the Wanda-pruned checkpoints that DELTA4-E takes as
input, and the pruning code is not part of this contribution. Batch: `input_ids` int64 `[1, 2048]`.

## Minimal smoke test

```bash
python -c "from datasets import load_dataset; d=load_dataset('allenai/c4', data_files='en/c4-validation.00000-of-00008.json.gz', split='train', revision='1588ec454efa1a09f29cd18ddd04fe05fc8653a2'); print(d[0]['text'][:80])"
```

## Leakage and privacy checks

Calibration only; never used for evaluation (evaluation uses `text.wikitext2.test`). Web text; not redistributed here.
