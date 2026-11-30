"""Shared helpers for the Gemma 4 31B study (model-agnostic replacements for the Qwen-specific
pieces of the Wanda pruning script and delta4/e2e_tc.py).

The bf16 model (~58 GB of text weights) does not fit the 48 GB slice or the 48 GB job RAM, so
nothing here loads the whole model: the text model is built on the meta device and each decoder
layer is materialised on the GPU straight from the safetensors shards when it is needed.
"""
import gzip, json, os, random, sys, time
from collections import UserDict

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, Gemma4TextRotaryEmbedding

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA4 = os.path.join(os.path.dirname(HERE), "delta4")
sys.path.insert(0, DELTA4)

MODELS = "/data/models"
DENSE = f"{MODELS}/gemma-4-31B"
C4_FILE = "/data/datasets/c4/en/c4-validation.00000-of-00008.json.gz"
WIKI_TEST = "/data/datasets/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
RESULTS = os.path.join(HERE, "results")
ENC = "/data/tmp/gemma4_enc"          # cached DELTA4-E v2 encodings (data, regenerable)
PFX = "model.language_model."                    # checkpoint key prefix of the text model
DEV = "cuda"


def model_dir(sp):
    return DENSE if str(sp) in ("0", "dense") else f"{MODELS}/gemma-4-31B-wanda-{sp}"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Ckpt:
    """Lazy reader of a sharded safetensors checkpoint."""

    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def get(self, key):
        f = self.wm[key]
        if f not in self.h:
            self.h[f] = safe_open(f"{self.d}/{f}", framework="pt", device="cpu")
        return self.h[f].get_tensor(key)

    def has(self, key):
        return key in self.wm


def text_config(d=DENSE):
    cfg = AutoConfig.from_pretrained(d).text_config
    cfg._attn_implementation = "sdpa"
    return cfg


def layer_type(cfg, li):
    return cfg.layer_types[li]


# decoder linears per layer (global = full-attention layers have k == v, so no v_proj)
def linear_names(cfg, li):
    attn = ["q_proj", "k_proj", "v_proj"] if cfg.layer_types[li] == "sliding_attention" else ["q_proj", "k_proj"]
    return [f"self_attn.{p}" for p in attn] + ["self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


# matrices as the kernels see them: fused q/k(/v), o, fused gate/up, down
def fused_groups(cfg, li):
    attn = linear_names(cfg, li)[:-4]
    return [("qkv" if len(attn) == 3 else "qk", attn), ("o", ["self_attn.o_proj"]),
            ("gateup", ["mlp.gate_proj", "mlp.up_proj"]), ("down", ["mlp.down_proj"])]


def load_fused(ck, li, parts):
    return torch.cat([ck.get(f"{PFX}layers.{li}.{p}.weight") for p in parts]).to(DEV, torch.bfloat16)


def build_meta(cfg, n_layers=None):
    """Gemma4ForCausalLM (text only) on the meta device, with embedding / final norm / rotary /
    tied LM head materialised on the GPU from the checkpoint. Decoder layers stay on meta."""
    ck = Ckpt(DENSE)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Gemma4ForCausalLM(cfg)
    torch.set_default_dtype(old)
    tm = model.model
    if n_layers is not None:
        tm.layers = tm.layers[:n_layers]
    tm.embed_tokens.to_empty(device=DEV)
    tm.embed_tokens.weight.data.copy_(ck.get(PFX + "embed_tokens.weight"))
    tm.embed_tokens.embed_scale = torch.tensor(cfg.hidden_size ** 0.5, device=DEV)
    tm.norm.to_empty(device=DEV)
    tm.norm.weight.data.copy_(ck.get(PFX + "norm.weight"))
    tm.rotary_emb = Gemma4TextRotaryEmbedding(cfg).to(DEV)
    model.lm_head.weight = tm.embed_tokens.weight          # tied
    model.eval()
    return model


def materialize_layer(layer, ck, li, skip=()):
    """Move decoder layer li from meta to the GPU and fill every parameter/buffer from ck.
    Names in `skip` (e.g. linears that will be replaced) are left uninitialised."""
    layer.to_empty(device=DEV)
    sd = layer.state_dict(keep_vars=True)
    for n, t in sd.items():
        if any(n.startswith(s) for s in skip):
            continue
        t.data.copy_(ck.get(f"{PFX}layers.{li}.{n}"))
    return layer


def unload_layer(layer):
    layer.to("meta")
    torch.cuda.empty_cache()


@torch.no_grad()
def layer_kwargs(model, seqlen):
    """Keyword arguments the text model passes to each layer type for one sequence of length
    seqlen (rotary cos/sin, causal / sliding-window masks, position ids), recorded by running the
    model's own forward with stub layers."""
    tm = model.model
    store = {}

    class Rec(nn.Module):
        def __init__(self, lt):
            super().__init__()
            self.lt = lt

        def forward(self, hidden_states, per_layer_input=None, **kw):
            store.setdefault(self.lt, {k: v for k, v in kw.items() if k != "shared_kv_states"})
            return hidden_states

    real = tm.layers
    tm.layers = nn.ModuleList([Rec(lt) for lt in model.config.layer_types])
    tm(input_ids=torch.zeros(1, seqlen, dtype=torch.long, device=DEV), use_cache=False)
    tm.layers = real
    return store


def run_layer(layer, lt, kw, x):
    """x [b, L, H] -> layer output, using recorded kwargs kw[lt]."""
    return layer(x, None, shared_kv_states=UserDict(), **kw[lt])


def bos_windows(tok, ids, seqlen):
    """Split a token stream into windows of seqlen-1 tokens, each with BOS prepended."""
    n = ids.numel() // (seqlen - 1)
    w = ids[: n * (seqlen - 1)].view(n, seqlen - 1)
    return torch.cat([torch.full((n, 1), tok.bos_token_id, dtype=torch.long), w], 1)


def calib_samples(tok, n, seqlen, seed):
    """n random windows of seqlen-1 tokens from C4 validation documents, BOS prepended
    (same sampling as the Wanda pruning script)."""
    random.seed(seed)
    with gzip.open(C4_FILE, "rt") as f:
        docs = [json.loads(line)["text"] for line in f]
    out = []
    while len(out) < n:
        ids = tok(random.choice(docs), add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] <= seqlen - 1:
            continue
        i = random.randint(0, ids.shape[1] - seqlen)
        out.append(ids[:, i:i + seqlen - 1])
    x = torch.cat(out, 0)
    return torch.cat([torch.full((n, 1), tok.bos_token_id, dtype=torch.long), x], 1)


def wikitext_windows(tok, seqlen):
    import pandas as pd
    text = "\n\n".join(pd.read_parquet(WIKI_TEST)["text"])
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return bos_windows(tok, ids, seqlen)


# ---- cached encodings (Delta4EFast2 objects without re-running the encoder) ----
ENC_KEYS = ("blob", "toff", "cb", "maxt", "nnz", "padded", "bytes", "nexp", "nexc", "shape", "RB", "KC", "pair")


def enc_state(m):
    return {k: getattr(m, k) for k in ENC_KEYS}


def enc_restore(state):
    from d4tc import Delta4EFast2
    m = Delta4EFast2.__new__(Delta4EFast2)
    for k in ENC_KEYS:
        v = state[k]
        setattr(m, k, v.to(DEV) if torch.is_tensor(v) else v)
    return m


def enc_path(sp, li):
    return f"{ENC}/{sp}/layer{li:02d}.pt"
