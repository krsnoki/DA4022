"""Where does one decode step go? GPU kernel time per category (CUPTI via torch.profiler), dense
vs sparse, for one batch size. Eager steps (no graph) so every kernel is attributed; launch gaps are
excluded because only device time is summed.

  python3 e2e_profile.py /data/models/Qwen3-8B-wanda-50 --fmt d4 --batch 1
"""
import argparse, collections, os, sys

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, StaticCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d4tc import ext
from e2e_tc import TCFused, TCFusedPart, TCLinear, TCMat


def category(name):
    n = name.lower()
    if "d4ps" in n or "d4tc_kernel" in n or "d4rg" in n:
        return "sparse linear kernel"
    if "fill" in n or "memset" in n:
        return "zero-fill"
    if ("copy" in n or "convert" in n or "to_copy" in n) and "elementwise" in n:
        return "cast / copy"
    if "gemv" in n or "gemm" in n or "cutlass" in n or "xmma" in n or "sm90" in n or "sm80" in n or "nvjet" in n:
        return "dense GEMM/GEMV (cuBLAS)"
    if "flash" in n or "attention" in n or "softmax" in n or "fmha" in n:
        return "attention"
    if "reduce" in n or "norm" in n or "rsqrt" in n or "pow" in n or "mean" in n:
        return "norm / reductions"
    if "elementwise" in n or "vectorized" in n or "silu" in n or "mul" in n or "add" in n:
        return "elementwise"
    if "index" in n or "scatter" in n or "gather" in n or "cat" in n:
        return "index / cat"
    return "other"


@torch.no_grad()
def step_profile(model, B, label, steps=8):
    dev = "cuda"
    ids = torch.full((B, 1), 785, dtype=torch.long, device=dev)
    cache = StaticCache(config=model.config, max_cache_len=64)
    pos = torch.zeros((B, 1), dtype=torch.long, device=dev)
    lg = model(ids, past_key_values=cache, position_ids=pos, use_cache=True).logits
    tok = lg[:, -1].argmax(-1, keepdim=True)
    for i in range(3):                                   # warm up
        pos += 1
        tok = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(steps):
            pos += 1
            tok = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
    cat, top = collections.Counter(), collections.Counter()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            t = getattr(e, "device_time_total", 0) or getattr(e, "cuda_time_total", 0)
            cat[category(e.name)] += t
            top[e.name[:90]] += t
    tot = sum(cat.values())
    print(f"== {label}, batch {B}: GPU time per step {tot / steps / 1000:.2f} ms", flush=True)
    for k, v in cat.most_common():
        print(f"   {k:<28} {v / steps / 1000:7.3f} ms  {100 * v / tot:5.1f} %", flush=True)
    print("   top kernels:", flush=True)
    for k, v in top.most_common(8):
        print(f"     {v / steps / 1000:7.3f} ms  {k}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fmt", default="d4")
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    ext()
    model = AutoModelForCausalLM.from_pretrained(a.path, dtype=torch.bfloat16).to("cuda").eval()
    step_profile(model, a.batch, "dense")
    for li, layer in enumerate(model.model.layers):
        for mod, names in ((layer.self_attn, ["q_proj", "k_proj", "v_proj"]), (layer.mlp, ["gate_proj", "up_proj"])):
            g = TCFused([getattr(mod, nm) for nm in names], a.fmt)
            for i, nm in enumerate(names):
                setattr(mod, nm, TCFusedPart(g, i))
            if li == 0:
                g.mat.tune([a.batch])
        for mod, nm in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
            m = TCMat(getattr(mod, nm).weight.data, a.fmt)
            setattr(mod, nm, TCLinear(m))
            if li == 0:
                m.tune([a.batch])
        torch.cuda.empty_cache()
    step_profile(model, a.batch, f"sparse {a.fmt}")


if __name__ == "__main__":
    main()
