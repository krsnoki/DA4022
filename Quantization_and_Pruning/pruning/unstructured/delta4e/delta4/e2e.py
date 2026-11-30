"""End-to-end decode speed and memory of a pruned Qwen3-8B: dense bf16 weights vs DELTA4 (paper Table 1).

  python3 e2e.py /data/models/Qwen3-8B-wanda-50 [ntokens] [--fused]

Generates ntokens (default 100) greedily from a one-token prompt, first with dense weights
(cuBLAS), then after converting every decoder linear layer to DELTA4. Embedding and LM head
stay dense, as Wanda does not prune them.
"""
import json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta4 import Delta4Fused, Delta4FusedPart, Delta4Linear, ext

OUT = "/data/delta4/results"


def gb(b):
    return b / 2 ** 30


def weight_bytes(model):
    """Bytes of all weights the model holds on the GPU (dense params + DELTA4 storage)."""
    b = sum(p.numel() * p.element_size() for p in model.parameters())
    groups = set()
    for m in model.modules():
        if isinstance(m, Delta4Linear):
            b += m.m.storage_bytes()
        elif isinstance(m, Delta4FusedPart) and id(m.group) not in groups:
            groups.add(id(m.group))
            b += m.group.m.storage_bytes()
    return b


@torch.no_grad()
def decode(model, ids, n):
    model.generate(ids, max_new_tokens=8, min_new_tokens=8, do_sample=False)  # warm up
    torch.cuda.synchronize()
    t = time.time()
    out = model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
    torch.cuda.synchronize()
    dt = time.time() - t
    return out[0, ids.shape[1]:], n / dt


@torch.no_grad()
def decode_graph(model, ids, n):
    """Greedy decoding with each step captured as one CUDA graph (static KV cache): removes the
    Python / kernel-launch overhead so the step time is the GPU time. Returns tokens, tok/s."""
    dev = ids.device
    L = ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=L + n + 8)
    logits = model(ids, past_key_values=cache, position_ids=torch.arange(L, device=dev)[None], use_cache=True).logits
    tok = logits[0, -1].argmax().view(1, 1).clone()
    pos = torch.full((1, 1), L, dtype=torch.long, device=dev)
    out = torch.zeros(n, dtype=torch.long, device=dev)
    step = torch.zeros(1, dtype=torch.long, device=dev)
    out[0] = tok[0, 0]
    step += 1
    lens = [layer.cumulative_length for layer in cache.layers]
    saved = [t.clone() for t in lens]

    def one_step():
        lg = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits
        nxt = lg[0, -1].argmax().view(1, 1)
        tok.copy_(nxt)
        out.index_copy_(0, step, nxt.view(1))
        step.add_(1)
        pos.add_(1)

    state = [t.clone() for t in (tok, pos, out, step)]

    def restore():
        for t, s0 in zip(lens, saved):
            t.copy_(s0)
        for t, s0 in zip((tok, pos, out, step), state):
            t.copy_(s0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            one_step()
            restore()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        one_step()
    restore()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n - 1):
        g.replay()
    torch.cuda.synchronize()
    dt = time.time() - t
    return out, (n - 1) / dt


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 100
    fused = "--fused" in sys.argv
    reps = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--repeats=")), 1)
    name = os.path.basename(path.rstrip("/")) + ("-fused" if fused else "")
    ext()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    ids = tok("The", return_tensors="pt").input_ids.cuda()

    dense_bytes = weight_bytes(model)
    out_dense, tps_dense = decode(model, ids, n)
    g_dense = [decode_graph(model, ids, n) for _ in range(reps)]
    gout_dense, gtps_dense = g_dense[0][0], sum(t for _, t in g_dense) / reps
    gsd_dense = (sum((t - gtps_dense) ** 2 for _, t in g_dense) / max(reps - 1, 1)) ** 0.5
    print(f"{name} dense : weights {gb(dense_bytes):6.2f} GiB, {tps_dense:6.2f} tok/s (HF eager),"
          f" {gtps_dense:6.2f} tok/s (CUDA graph); graph tokens == eager: {(gout_dense == out_dense).float().mean().item() * 100:.0f}%", flush=True)

    # Convert decoder linears to DELTA4, one layer at a time (dense weights freed as we go).
    # fused: q/k/v -> one matrix, gate/up -> one matrix (fewer, larger kernel launches)
    t = time.time()
    lin_dense = lin_d4 = 0
    for layer in model.model.layers:
        groups = [(layer.self_attn, ["q_proj", "k_proj", "v_proj"]), (layer.mlp, ["gate_proj", "up_proj"])] if fused else []
        for mod, names in groups:
            lins = [getattr(mod, nm) for nm in names]
            g = Delta4Fused(lins)
            lin_dense += sum(l.weight.numel() * 2 for l in lins)
            lin_d4 += g.m.storage_bytes()
            for i, nm in enumerate(names):
                setattr(mod, nm, Delta4FusedPart(g, i))
            del lins
        for pname, mod in list(layer.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, torch.nn.Linear):
                    d4 = Delta4Linear(child)
                    lin_dense += child.weight.numel() * 2
                    lin_d4 += d4.m.storage_bytes()
                    setattr(mod, cname, d4)
                    del child
        torch.cuda.empty_cache()
    print(f"converted to DELTA4{' (fused qkv, gate/up)' if fused else ''} in {time.time() - t:.0f}s;"
          f" decoder linears {gb(lin_dense):.2f} -> {gb(lin_d4):.2f} GiB (effd {lin_d4 / lin_dense:.3f})", flush=True)

    d4_bytes = weight_bytes(model)
    torch.cuda.reset_peak_memory_stats()
    out_d4, tps_d4 = decode(model, ids, n)
    g_d4 = [decode_graph(model, ids, n) for _ in range(reps)]
    gout_d4, gtps_d4 = g_d4[0][0], sum(t for _, t in g_d4) / reps
    gsd_d4 = (sum((t - gtps_d4) ** 2 for _, t in g_d4) / max(reps - 1, 1)) ** 0.5
    if reps > 1:
        print(f"CUDA graph over {reps} repeats: dense {gtps_dense:.2f} +- {gsd_dense:.2f} tok/s, DELTA4 {gtps_d4:.2f} +- {gsd_d4:.2f}"
              f" tok/s, speedup {gtps_d4 / gtps_dense:.3f}; all repeats same tokens: "
              f"{all(bool((o == gout_d4).all()) for o, _ in g_d4)}", flush=True)
    same = (out_d4 == out_dense).float().mean().item()
    diff = (out_d4 != out_dense).nonzero()
    first_diff = int(diff[0]) if diff.numel() else None
    print(f"{name} DELTA4: weights {gb(d4_bytes):6.2f} GiB, {tps_d4:6.2f} tok/s (HF eager, x{tps_d4 / tps_dense:.2f}),"
          f" {gtps_d4:6.2f} tok/s (CUDA graph, x{gtps_d4 / gtps_dense:.2f}); x{dense_bytes / d4_bytes:.2f} less memory;"
          f" {same * 100:.0f}% tokens identical to dense, first difference at token {first_diff}", flush=True)
    print("text:", tok.decode(out_d4).replace("\n", " ")[:300], flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/e2e_{name}{'_rep' + str(reps) if reps > 1 else ''}.json", "w") as f:
        json.dump(dict(model=name, ntokens=n, dense_gib=gb(dense_bytes), delta4_gib=gb(d4_bytes),
                       linear_dense_gib=gb(lin_dense), linear_delta4_gib=gb(lin_d4),
                       tps_dense=tps_dense, tps_delta4=tps_d4, same_tokens=same, first_diff=first_diff,
                       graph_tps_dense=gtps_dense, graph_tps_delta4=gtps_d4, repeats=reps,
                       graph_tps_dense_all=[t for _, t in g_dense], graph_tps_delta4_all=[t for _, t in g_d4],
                       peak_alloc_gib=gb(torch.cuda.max_memory_allocated())), f, indent=1)


if __name__ == "__main__":
    main()
