"""Per-operation GPU time of one decode step, dense bf16 vs DELTA4-E (fast2p incl. v5), Qwen3-8B.

Leaf modules are wrapped (forward hooks) in NVTX ranges "<label>|<op>|B<batch>"; run under nsys and read
`nvtx_kern_sum`, which attributes every GPU kernel to the leaf range that launched it (exact, no nesting):
embed, norm (input + post-attention), qkv, qk_norm, o_proj, gateup, act (SiLU * mul), down, final_norm, lm_head.
Kernels outside any leaf range = attention (RoPE, KV-cache update, SDPA), residual adds, argmax: "rest".
Each step is also wrapped in "<label>|step|B<batch>" for the total. Eager steps (no CUDA graph); device time only.
  nsys profile --trace=cuda,nvtx -o out/breakdown_50 python3 e2e_breakdown.py /data/models/Qwen3-8B-wanda-50
  python3 parse_breakdown.py out/breakdown_50
"""
import argparse, collections, json, os, sys
D4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, D4)
import torch
from transformers import AutoModelForCausalLM, StaticCache
from d4tc import ext
from e2e_tc import TCFused, TCFusedPart, TCLinear, TCMat

OPS = ["embed", "norm", "qkv", "qk_norm", "attn_core", "o_proj", "gateup", "act", "down", "final_norm", "lm_head", "outside"]


STATE = {"label": "dense", "B": 1, "on": False}


def tag(module, op):
    def pre(m, a):
        if STATE["on"]:
            torch.cuda.nvtx.range_push(f"{STATE['label']}|{op}|B{STATE['B']}")
    def post(m, a, o):
        if STATE["on"]:
            torch.cuda.nvtx.range_pop()
    module.register_forward_pre_hook(pre)
    module.register_forward_hook(post)


def add_tags(model):
    mm = model.model
    tag(mm.embed_tokens, "embed"); tag(mm.norm, "final_norm"); tag(model.lm_head, "lm_head")
    for L in mm.layers:
        a, m = L.self_attn, L.mlp
        tag(L.input_layernorm, "norm"); tag(L.post_attention_layernorm, "norm")
        for nm in ("q_proj", "k_proj", "v_proj"):
            tag(getattr(a, nm), "qkv")
        tag(a.o_proj, "o_proj")
        for nm in ("q_norm", "k_norm"):
            if hasattr(a, nm):
                tag(getattr(a, nm), "qk_norm")
        tag(m.gate_proj, "gateup"); tag(m.up_proj, "gateup"); tag(m.down_proj, "down"); tag(m.act_fn, "act")


@torch.no_grad()
def run_steps(model, label, B, steps=8):
    STATE["label"], STATE["B"] = label, B
    ids = torch.full((B, 1), 785, dtype=torch.long, device="cuda")
    cache = StaticCache(config=model.config, max_cache_len=64)
    pos = torch.zeros((B, 1), dtype=torch.long, device="cuda")
    tok = model(ids, past_key_values=cache, position_ids=pos, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(3):
        pos += 1
        tok = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    STATE["on"] = True
    for _ in range(steps):
        pos += 1
        torch.cuda.nvtx.range_push(f"{label}|step|B{B}")
        tok = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    STATE["on"] = False
    print(f"ran {label} B={B}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--batches", default="1,4,16,32,64")
    ap.add_argument("--fmt", default="fast2p")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    bs = [int(b) for b in a.batches.split(",")]
    ext()
    model = AutoModelForCausalLM.from_pretrained(a.path, dtype=torch.bfloat16).to("cuda").eval()
    add_tags(model)
    for B in bs:
        run_steps(model, "dense", B)
    for li, layer in enumerate(model.model.layers):       # replace the linears, keeping the tagged module names
        for mod, names in ((layer.self_attn, ["q_proj", "k_proj", "v_proj"]), (layer.mlp, ["gate_proj", "up_proj"])):
            g = TCFused([getattr(mod, nm) for nm in names], a.fmt)
            for i, nm in enumerate(names):
                p = TCFusedPart(g, i)
                tag(p, "qkv" if mod is layer.self_attn else "gateup")
                setattr(mod, nm, p)
            if li == 0:
                g.mat.tune(bs)
        for mod, nm in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
            m = TCMat(getattr(mod, nm).weight.data, a.fmt)
            lin = TCLinear(m)
            tag(lin, "o_proj" if nm == "o_proj" else "down")
            setattr(mod, nm, lin)
            if li == 0:
                m.tune(bs)
        torch.cuda.empty_cache()
    for B in bs:
        run_steps(model, "delta4e", B)


if __name__ == "__main__":
    main()
