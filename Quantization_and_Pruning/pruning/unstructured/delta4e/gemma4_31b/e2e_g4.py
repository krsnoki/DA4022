"""End-to-end batched greedy decoding of Wanda Gemma 4 31B with DELTA4-E v2 (as delta4/e2e_tc.py --fmt fast2p),
each decode step one CUDA graph, B = 1/4/16/32/64.

The bf16 text model (~57 GB of decoder weights + 2.8 GB embedding) does not fit the 48 GB slice, so:
  --layers 60 (full model): compressed only; there is no dense baseline on this GPU.
  --layers 12 / 30 --dense: the first N decoder layers (same 5 sliding : 1 full pattern) + embedding, final
      norm and LM head, run dense (cuBLAS) and then compressed in the same process. This is a truncated
      network (its tokens are meaningless) used only to time dense vs compressed on identical work.
Matrices come from encode_g4.py's cache (bit-exact checked there); launch configs are autotuned per
(shape, batch) with e2e_tc.cands("fast2p", B).

  python3 e2e_g4.py 50 --layers 60
  python3 e2e_g4.py 50 --layers 30 --dense
"""
import argparse, json, os, time

import torch
from transformers import AutoTokenizer

from g4 import (DENSE, DEV, RESULTS, Ckpt, build_meta, enc_path, enc_restore, fused_groups, log, materialize_layer,
                model_dir, text_config)
from d4tc import ext
from e2e_tc import WORDS, TCFusedPart, TCLinear, TCMat, decode_graph


def tcmat(state, batches):
    m = TCMat.__new__(TCMat)
    m.m = enc_restore(state)
    m.R, m.C = m.m.shape
    m.fmt = "fast2p"
    m.tune(batches)                     # no-op once this shape is tuned
    return m


class Fused:
    """q/k(/v) or gate/up as one compressed matrix; the first projection computes all outputs."""

    def __init__(self, mat, sizes):
        self.mat, self.sizes, self.out = mat, sizes, None

    def run(self, x):
        y = self.mat(x.reshape(-1, x.shape[-1]))
        self.out = [t.reshape(*x.shape[:-1], n) for t, n in zip(y.split(self.sizes, -1), self.sizes)]
        return self.out


def convert_layer(layer, enc, cfg, li, batches):
    nbytes = 0
    for g, parts in fused_groups(cfg, li):
        m = tcmat(enc[g], batches)
        nbytes += m.m.bytes
        mods = [layer.get_submodule(p.rsplit(".", 1)[0]) for p in parts]
        names = [p.rsplit(".", 1)[1] for p in parts]
        if len(parts) == 1:
            setattr(mods[0], names[0], TCLinear(m))
        else:
            fu = Fused(m, [getattr(mods[0], n).weight.shape[0] for n in names])
            for i, (mod, n) in enumerate(zip(mods, names)):
                setattr(mod, n, TCFusedPart(fu, i))
    return nbytes


def measure(model, ids_for, batches, steps, reps, tag, res, ref=None):
    out = {}
    for B in batches:
        runs = [decode_graph(model, ids_for(B), steps) for _ in range(reps)]
        tps = sorted(r[1] for r in runs)[len(runs) // 2]
        ms = sorted(r[2] for r in runs)[len(runs) // 2]
        res[B] = dict(tok_s=tps, ms_step=ms)
        out[B] = runs[0][0]
        extra = ""
        if ref is not None:
            same = (runs[0][0] == ref[B]).float().mean().item()
            res[B]["same_tokens"] = same
            extra = f"  | tokens identical to dense {same * 100:.1f}%"
        log(f"  {tag:<6} B={B:>3}: {ms:7.2f} ms/step  {tps:8.1f} tok/s{extra}")
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sp")
    ap.add_argument("--layers", type=int, default=60)
    ap.add_argument("--dense", action="store_true", help="also time the dense (cuBLAS) model first")
    ap.add_argument("--batches", default="1,4,16,32,64")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    batches = [int(b) for b in a.batches.split(",")]
    ext()
    cfg = text_config()
    tok = AutoTokenizer.from_pretrained(DENSE)
    model = build_meta(cfg, n_layers=a.layers)
    L = len(model.model.layers)
    first = [tok(w, add_special_tokens=False).input_ids[0] for w in WORDS]
    ids_for = lambda B: torch.tensor([[tok.bos_token_id, first[i % len(first)]] for i in range(B)], device=DEV)
    emb_gib = model.model.embed_tokens.weight.numel() * 2 / 2 ** 30
    res = dict(sp=a.sp, layers=L, steps=a.steps, batches=batches, dense={}, sparse={})
    log(f"gemma-4-31B-wanda-{a.sp}, first {L} of {cfg.num_hidden_layers} layers, {torch.cuda.get_device_name()}, "
        f"{a.steps} steps, embedding/LM head {emb_gib:.2f} GiB (dense, tied)")
    ck = Ckpt(model_dir(a.sp))
    t = time.time()
    if a.dense:
        lin = 0
        for li in range(L):
            materialize_layer(model.model.layers[li], ck, li)
            lin += sum(p.numel() * 2 for n, p in model.model.layers[li].named_parameters() if "proj" in n)
        res["dense_linear_gib"] = lin / 2 ** 30
        log(f"dense: {L} layers loaded in {time.time() - t:.0f}s, decoder linears {lin / 2 ** 30:.2f} GiB, "
            f"allocated {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")
        dense_out = measure(model, ids_for, batches, a.steps, a.reps, "dense", res["dense"])
    else:
        dense_out = None
    t = time.time()
    tune_sizes = sorted(set(batches) | {2 * b for b in batches})   # prefill (BOS + word) has 2B rows
    enc_bytes, dense_bytes = 0, 0
    for li in range(L):
        layer = model.model.layers[li]
        lin = [n for n, _ in layer.named_parameters() if "proj" in n]
        if not a.dense:
            materialize_layer(layer, ck, li, skip=tuple(n.rsplit(".", 1)[0] for n in lin))
        dense_bytes += sum(layer.get_parameter(n).numel() * 2 for n in lin)
        enc_bytes += convert_layer(layer, torch.load(enc_path(a.sp, li)), cfg, li, tune_sizes)
        torch.cuda.empty_cache()
    res.update(dense_linear_gib=dense_bytes / 2 ** 30, enc_linear_gib=enc_bytes / 2 ** 30, emb_gib=emb_gib,
               tuned={f"{k[1]}x{k[2]}": v for k, v in TCMat.tuned.items()},
               tuned_us={f"{k[1]}x{k[2]}": v for k, v in TCMat.times.items()})
    log(f"compressed: {L} layers in {time.time() - t:.0f}s, decoder linears {dense_bytes / 2 ** 30:.2f} -> "
        f"{enc_bytes / 2 ** 30:.2f} GiB, allocated {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")
    sp_out = measure(model, ids_for, batches, a.steps, a.reps, "d4e-v2", res["sparse"], dense_out)
    if a.dense:
        for B in batches:
            res["sparse"][B]["speedup"] = res["sparse"][B]["tok_s"] / res["dense"][B]["tok_s"]
            log(f"  speedup B={B:>3}: x{res['sparse'][B]['speedup']:.2f}")
    res["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    log(f"peak allocated {res['peak_gib']:.1f} GiB")
    log("text (row 0): " + tok.decode(sp_out[batches[-1]][:, 0]).replace("\n", " ")[:200])
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(res, open(f"{RESULTS}/e2e_{a.sp}_L{L}{'_dense' if a.dense else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
