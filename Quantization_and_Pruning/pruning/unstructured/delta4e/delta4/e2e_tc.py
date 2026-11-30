"""End-to-end batched greedy decoding of a pruned Qwen3-8B: dense cuBLAS vs tiled DELTA4 /
DELTA4-E on tensor cores (d4tc.py), batch 1-64, each decode step captured as one CUDA graph.

  python3 e2e_tc.py /data/models/Qwen3-8B-wanda-50 --fmt d4e [--batches 1,4,16,32,64] [--steps 64]

Every decoder linear is replaced (q/k/v and gate/up fused into one matrix each, as in e2e.py);
embedding and LM head stay dense. Launch configs are autotuned once per (matrix shape, batch)
on the first layer. Each batch row starts from a different one-token prompt.
"""
import argparse, json, os, sys, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_spmv import bench
from d4tc import Delta4EFast2, Delta4ETiled, Delta4Tiled, ext
try:
    from d4tc import Delta4EDense
except ImportError:          # dense LM-head codec archived (slower than cuBLAS, see DELTA4E.md)
    Delta4EDense = None

OUT = "/data/delta4/results"
WORDS = ("The A In It We He She They This That When If There One My Our Your His Her Their What How Why Where "
         "Who Which After Before During Today Yesterday Tomorrow Now Then Here Some Many Most All Every Each No "
         "Not Only Even Just Also Still Yet So But And Or For From With About Under Over Between Into Through "
         "Without Against Among Since Until").split()

# candidate launch configs per batch (same families as bench_d4e.py)
OLD = {1: [130, 141], 2: [230, 241], 4: [430, 431, 421], 8: [830, 831, 821], 16: [821, 830, 831],
       32: [821, 831], 64: [821, 831]}
_PS = [142, 133, 242, 233, 432, 422, 822, 831]


def cands(fmt, B):
    key = min((k for k in OLD if k >= B), default=64)
    ps = [s for s in _PS if (s // 100) * 8 <= max(B, 8) and (s // 100) * 8 * 4 >= B]
    if fmt == "d4e":
        return [(30000 + s, 1) for s in ps]
    if fmt == "dense":
        return [(60000 + s, 1) for s in ps]
    if fmt == "fast2p":
        nf = lambda c: (c // 100) % 10
        allc = (271142, 271133, 271242, 271233, 271432, 78242, 78442, 78432, 78841, 230841, 230831, 230861, 245841,
                634442, 633442, 633841, 634841, 634861)   # 63xxxx = v5 dual-tile consumer (DELTA4E.md 5.18)
        return [(c, 1) for c in allc if nf(c) * 8 <= max(B, 8) and nf(c) * 32 >= B]
    if fmt == "fast2":
        p5 = [s for s in (142, 133, 242, 233, 432, 822) if (s // 100) * 8 <= max(B, 8) and (s // 100) * 32 >= B]
        w5 = [s for s in (142, 242, 442, 841, 832) if (s // 100) * 8 <= max(B, 8) and (s // 100) * 32 >= B]
        return [(81000 + s, 1) for s in p5] + [(77000 + s, 1) for s in w5]
    return [(c, k) for c in OLD[key] for k in (1, 2, 4, 6, 8)] + [(20000 + s, 1) for s in ps]


FORMATS = {"d4": Delta4Tiled, "d4e": Delta4ETiled, "dense": Delta4EDense, "fast2": Delta4EFast2,
           "fast2p": lambda W: Delta4EFast2(W, pair=2)}   # paired row blocks (one encoding, all batch sizes)


class TCMat:
    """One compressed matrix + its tuned launch config per batch size (shared per shape)."""
    tuned, times, choice = {}, {}, {}

    def __init__(self, W, fmt):
        self.R, self.C = W.shape
        self.fmt = fmt
        self.m = FORMATS[fmt](W)

    def cfg(self, n):
        return TCMat.tuned[(self.fmt, self.R, self.C)][n]

    def __call__(self, x2):
        c, k = self.cfg(x2.shape[0])
        return self.m.mm(x2, cfg=c, ksplit=k)

    def tune(self, batches):
        key = (self.fmt, self.R, self.C)
        if key in TCMat.tuned:
            return
        res = {}
        for B in batches:
            x = torch.randn(B, self.C, dtype=torch.bfloat16, device="cuda")
            best = None
            for c, k in cands(self.fmt, B):
                try:
                    t = bench(lambda: self.m.mm(x, cfg=c, ksplit=k), iters=30, warmup=5)
                except RuntimeError:
                    continue
                if best is None or t < best[0]:
                    best = (t, c, k)
            res[B] = (best[1], best[2])
            TCMat.times.setdefault(key, {})[B] = best[0]
            print(f"   tuned {self.fmt} {self.R}x{self.C} B={B}: cfg {best[1]} ksplit {best[2]} ({best[0]:.1f} us)", flush=True)
        TCMat.tuned[key] = res


def make_mat(W, fmt, batches, first):
    """fmt 'auto': on the first layer time DELTA4 and DELTA4-E for this shape, keep the faster
    (smallest summed time over the batch sizes); later layers reuse the choice."""
    if fmt != "auto":
        m = TCMat(W, fmt)
        if first:
            m.tune(batches)
        return m
    key = tuple(W.shape)
    if key in TCMat.choice:
        return TCMat(W, TCMat.choice[key])
    ms = [TCMat(W, f) for f in ("d4", "d4e")]
    for m in ms:
        m.tune(batches)
    best = min(ms, key=lambda m: sum(TCMat.times[(m.fmt, m.R, m.C)].values()))
    TCMat.choice[key] = best.fmt
    print(f"   format for {key}: {best.fmt}", flush=True)
    return best


class TCLinear(torch.nn.Module):
    def __init__(self, mat):
        super().__init__()
        self.mat = mat

    def forward(self, x):
        y = self.mat(x.reshape(-1, x.shape[-1]))
        return y.view(*x.shape[:-1], self.mat.R)


class TCFused:
    """q/k/v or gate/up as one matrix; the first projection computes all, the others reuse."""

    def __init__(self, linears, fmt, batches=(), first=False):
        self.sizes = [l.weight.shape[0] for l in linears]
        self.mat = make_mat(torch.cat([l.weight.data for l in linears], 0), fmt, batches, first)
        self.out = None

    def run(self, x):
        y = self.mat(x.reshape(-1, x.shape[-1]))
        self.out = [t.reshape(*x.shape[:-1], n) for t, n in zip(y.split(self.sizes, -1), self.sizes)]
        return self.out


class TCFusedPart(torch.nn.Module):
    def __init__(self, group, i):
        super().__init__()
        self.group, self.i = group, i

    def forward(self, x):
        return (self.group.run(x) if self.i == 0 else self.group.out)[self.i]


@torch.no_grad()
def decode_graph(model, ids, n):
    """Greedy decoding of B sequences, each step one CUDA graph. Returns tokens [n, B], tok/s."""
    dev = ids.device
    B, L = ids.shape
    cache = StaticCache(config=model.config, max_cache_len=L + n + 8)
    logits = model(ids, past_key_values=cache, position_ids=torch.arange(L, device=dev)[None].expand(B, L),
                   use_cache=True).logits
    tok = logits[:, -1].argmax(-1, keepdim=True).clone()
    pos = torch.full((B, 1), L, dtype=torch.long, device=dev)
    out = torch.zeros(n, B, dtype=torch.long, device=dev)
    step = torch.zeros(1, dtype=torch.long, device=dev)
    out[0] = tok[:, 0]
    step += 1
    lens = [layer.cumulative_length for layer in cache.layers]
    saved = [t.clone() for t in lens]

    def one_step():
        lg = model(tok, past_key_values=cache, position_ids=pos, use_cache=True).logits
        nxt = lg[:, -1].argmax(-1, keepdim=True)
        tok.copy_(nxt)
        out.index_copy_(0, step, nxt.view(1, B))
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
    del g, cache
    return out, B * (n - 1) / dt, dt / (n - 1) * 1e3


def gib(model, extra=0):
    return (sum(p.numel() * p.element_size() for p in model.parameters()) + extra) / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fmt", default="fast2p", choices=["d4", "d4e", "fast2", "fast2p", "auto"])
    ap.add_argument("--lmhead", action="store_true", help="LM head as lossless exponent-coded dense matrix")
    ap.add_argument("--batches", default="1,4,16,32,64")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    batches = [int(b) for b in a.batches.split(",")]
    name = os.path.basename(a.path.rstrip("/"))
    ext()
    tokz = AutoTokenizer.from_pretrained(a.path)
    model = AutoModelForCausalLM.from_pretrained(a.path, dtype=torch.bfloat16).to("cuda").eval()
    first = [tokz(w, add_special_tokens=False).input_ids[0] for w in WORDS]
    print(f"{name}, {torch.cuda.get_device_name()}, format {a.fmt}, {a.steps} decode steps, {len(set(first))} distinct prompts", flush=True)

    def ids_for(B):
        return torch.tensor([[first[i % len(first)]] for i in range(B)], device="cuda")

    res = dict(model=name, fmt=a.fmt, steps=a.steps, dense={}, sparse={})
    dense_gib = gib(model)
    dense_out = {}
    for B in batches:
        runs = [decode_graph(model, ids_for(B), a.steps) for _ in range(a.reps)]
        dense_out[B] = runs[0][0]
        tps = sorted(r[1] for r in runs)[len(runs) // 2]
        ms = sorted(r[2] for r in runs)[len(runs) // 2]
        res["dense"][B] = dict(tok_s=tps, ms_step=ms)
        print(f"  dense  B={B:>3}: {ms:7.2f} ms/step  {tps:8.1f} tok/s", flush=True)

    # convert every decoder linear (fused q/k/v and gate/up)
    t = time.time()
    extra = 0
    for li, layer in enumerate(model.model.layers):
        for mod, names in ((layer.self_attn, ["q_proj", "k_proj", "v_proj"]), (layer.mlp, ["gate_proj", "up_proj"])):
            g = TCFused([getattr(mod, nm) for nm in names], a.fmt, batches, li == 0)
            extra += g.mat.m.bytes
            for i, nm in enumerate(names):
                setattr(mod, nm, TCFusedPart(g, i))
        for mod, nm in ((layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
            m = make_mat(getattr(mod, nm).weight.data, a.fmt, batches, li == 0)
            extra += m.m.bytes
            setattr(mod, nm, TCLinear(m))
        torch.cuda.empty_cache()
    if a.lmhead:
        m = TCMat(model.lm_head.weight.data, "dense")
        m.tune(batches)
        extra += m.m.bytes
        print(f"   LM head: {m.m.nexp} exponents, {m.m.nexc} patches, {m.m.bytes / 2 ** 30:.3f} GiB (dense {model.lm_head.weight.numel() * 2 / 2 ** 30:.3f})", flush=True)
        model.lm_head = TCLinear(m)
        torch.cuda.empty_cache()
    sparse_gib = gib(model, extra)
    print(f"converted in {time.time() - t:.0f}s: weights {dense_gib:.2f} -> {sparse_gib:.2f} GiB (x{dense_gib / sparse_gib:.2f} less)", flush=True)
    res.update(dense_gib=dense_gib, sparse_gib=sparse_gib)

    for B in batches:
        runs = [decode_graph(model, ids_for(B), a.steps) for _ in range(a.reps)]
        tps = sorted(r[1] for r in runs)[len(runs) // 2]
        ms = sorted(r[2] for r in runs)[len(runs) // 2]
        same = (runs[0][0] == dense_out[B]).float().mean().item()
        rows_same = (runs[0][0] == dense_out[B]).all(0).float().mean().item()
        d = res["dense"][B]["tok_s"]
        res["sparse"][B] = dict(tok_s=tps, ms_step=ms, speedup=tps / d, same_tokens=same, rows_identical=rows_same)
        print(f"  {a.fmt:<5} B={B:>3}: {ms:7.2f} ms/step  {tps:8.1f} tok/s  x{tps / d:.2f} vs dense"
              f"  | tokens identical {same * 100:.1f}%, sequences identical {rows_same * 100:.0f}%", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/e2e_tc_{name}_{a.fmt}{'_lmhead' if a.lmhead else ''}.json", "w") as f:
        json.dump(res, f, indent=1)
    print("text (row 0):", tokz.decode(runs[0][0][:, 0]).replace("\n", " ")[:200], flush=True)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
