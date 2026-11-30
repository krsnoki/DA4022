"""Sanity check of the e2e decode path (static cache, token by token) on the full compressed model:
teacher-forced NLL over the first 512 WikiText-2 test tokens and a greedy continuation of a real prompt.
  python3 tools/check_decode_g4.py 50"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, StaticCache
from g4 import DENSE, DEV, Ckpt, build_meta, enc_path, materialize_layer, model_dir, text_config, wikitext_windows
from e2e_g4 import convert_layer
from d4tc import ext

sp = sys.argv[1]
ext()
cfg = text_config()
tok = AutoTokenizer.from_pretrained(DENSE)
model = build_meta(cfg)
ck = Ckpt(model_dir(sp))
for li, layer in enumerate(model.model.layers):
    lin = [n for n, _ in layer.named_parameters() if "proj" in n]
    materialize_layer(layer, ck, li, skip=tuple(n.rsplit(".", 1)[0] for n in lin))
    convert_layer(layer, torch.load(enc_path(sp, li)), cfg, li, [1])
    torch.cuda.empty_cache()


@torch.no_grad()
def step_all(ids, n_extra=0):
    cache = StaticCache(config=model.config, max_cache_len=ids.numel() + n_extra + 8)
    logits, out = [], []
    for i in range(ids.numel()):
        lg = model(ids[i].view(1, 1), past_key_values=cache, position_ids=torch.tensor([[i]], device=DEV), use_cache=True).logits[0, -1]
        logits.append(lg.float())
    nxt = logits[-1].argmax()
    for j in range(n_extra):
        out.append(int(nxt))
        lg = model(nxt.view(1, 1), past_key_values=cache, position_ids=torch.tensor([[ids.numel() + j]], device=DEV), use_cache=True).logits[0, -1]
        nxt = lg.argmax()
    return torch.stack(logits), out


ids = wikitext_windows(tok, 513)[0].to(DEV)                      # BOS + 512 tokens
lg, _ = step_all(ids)
nll = F.cross_entropy(lg[:-1], ids[1:]).item()
print(f"wanda-{sp} compressed, decode path, WikiText-2 first 512 tokens: NLL {nll:.3f}, ppl {torch.exp(torch.tensor(nll)):.2f}", flush=True)
for prompt in ("The capital of France is", "def fibonacci(n):"):
    p = tok(prompt, return_tensors="pt").input_ids[0].to(DEV)
    _, out = step_all(p, 40)
    print(repr(prompt), "->", repr(tok.decode(out)), flush=True)
