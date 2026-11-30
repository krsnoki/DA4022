# Backbone model card: Qwen3-8B

- **Registry ID:** `text.qwen3-8b`
- **Modality:** text
- **Architecture:** `Qwen3ForCausalLM`, decoder-only, 36 layers, hidden size 4096, MLP 12288, vocabulary 151,936
- **Pretraining regime:** self_supervised (next-token prediction; see the official model card for post-training)
- **Training objective/data:** as documented in the [official model card](https://huggingface.co/Qwen/Qwen3-8B); not re-verified here
- **Weights URI and exact revision:** https://huggingface.co/Qwen/Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`
- **License/usage terms:** Apache-2.0
- **Tokenizer/processor revision:** same revision as the weights
- **Parent backbone (if fine-tuned):** none
- **Input/output contract:** token IDs `[B, L]` (int64) → logits `[B, L, 151936]`
- **Parameter count / weight size:** 8,190,735,360 parameters; 16.38 GB of bf16 safetensors (15.26 GiB)

## Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
rev = "b968826d9c46dd6066d109eabc6255188de91218"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=rev)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision=rev, dtype="bfloat16").cuda().eval()
```

## Preprocessing and outputs

Plain tokenizer, no chat template for perplexity or decode benchmarks. Outputs: `logits` `[B, L, vocab]`.

## Smoke test

```bash
python -c "from transformers import AutoConfig; c=AutoConfig.from_pretrained('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218'); print(c.num_hidden_layers, c.hidden_size)"   # 36 4096
```

## Caveats

- Used by DELTA4-E as the input to Wanda pruning (50 / 60 / 70 %); the pruned copies are local derivatives, not
  registered backbones, and are not redistributed.
- Needs ~16 GB of GPU memory in bf16.
