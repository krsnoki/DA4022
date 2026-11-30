# Backbone model card: Gemma 4 31B

- **Registry ID:** `text.gemma-4-31b`
- **Modality:** multimodal checkpoint; only the text decoder is used here
- **Architecture:** `Gemma4ForConditionalGeneration`; text decoder with 60 layers (50 sliding-window + 10 full-attention), hidden size 5376, MLP 21504, vocabulary 262,144
- **Pretraining regime:** self_supervised (next-token prediction; see the official model card)
- **Training objective/data:** as documented in the [official model card](https://huggingface.co/google/gemma-4-31B); not re-verified here
- **Weights URI and exact revision:** https://huggingface.co/google/gemma-4-31B @ `5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89`
- **License/usage terms:** Apache-2.0, per the model card ([Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license))
- **Tokenizer/processor revision:** same revision as the weights
- **Parent backbone (if fine-tuned):** none
- **Input/output contract:** token IDs `[B, L]` (int64) → logits `[B, L, 262144]` (text only)
- **Parameter count / weight size:** 31,273,088,876 parameters (Hugging Face safetensors metadata); 62.5 GB of bf16 safetensors

## Loading

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
rev = "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"
tok = AutoTokenizer.from_pretrained("google/gemma-4-31B", revision=rev)
model = AutoModelForImageTextToText.from_pretrained("google/gemma-4-31B", revision=rev, dtype="bfloat16")
```

DELTA4-E's scripts load it layer by layer (`gemma4_31b/g4.py`) because the dense and compressed models do not fit
on one 96 GB GPU together.

## Preprocessing and outputs

BOS + text tokens; no chat template for perplexity or decode benchmarks.

## Smoke test

```bash
python -c "from transformers import AutoConfig; c=AutoConfig.from_pretrained('google/gemma-4-31B', revision='5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89'); print(c.text_config.num_hidden_layers)"   # 60
```

## Caveats

- Requires transformers ≥ 5.x (tested 5.17.0).
- Pruned copies (Wanda 50 / 60 %) are local derivatives, not redistributed.
