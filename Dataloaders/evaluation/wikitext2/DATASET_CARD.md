# Dataset card: WikiText-2 (raw, v1), test split

- **Dataset ID:** `text.wikitext2.test`
- **Source URL / version:** https://huggingface.co/datasets/Salesforce/wikitext, config `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`
- **License/access terms:** CC BY-SA 3.0 and GFDL (Hugging Face dataset tags); not gated
- **Modality/task:** text / language-model perplexity
- **Role:** test
- **Split:** test
- **Number of examples:** 4,358 rows (lines); 146 windows of 2,048 Qwen3-8B tokens, 142 windows of 2,048 Gemma 4 31B tokens
- **Fields/labels:** `text`; no labels (next-token targets are the shifted inputs)
- **Preprocessing ID/version:** rows joined with `"\n\n"`, tokenized with the backbone's tokenizer at its pinned revision, split into non-overlapping 2,048-token windows (Gemma 4: BOS prepended to each window, `gemma4_31b/g4.py`); perplexity = exp(mean token NLL) with shifted labels
- **Tokenizer/processor revision:** the backbone's revision (`Backbones/registry.yaml`)
- **Seed/sampling strategy:** none (every window, in order)
- **Cache/download location:** `/data/datasets/wikitext/` on the project cluster (not committed)

## Loader contract

No loader code is added by this contribution: the perplexity numbers come from the (external) pruning step. A window
batch is `input_ids` int64 `[1, 2048]`, no padding.

## Minimal smoke test

```bash
python -c "from datasets import load_dataset; d=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='test',revision='b08601e04326c79dfdd32d625aee71d232d685c3'); print(len(d))"   # 4358
```

## Leakage and privacy checks

Used only for evaluation. Calibration uses a different corpus (`text.c4.calibration`), so there is no overlap between
calibration and evaluation data. Public Wikipedia text; redistribution under its licence is allowed, but nothing is
committed here.
