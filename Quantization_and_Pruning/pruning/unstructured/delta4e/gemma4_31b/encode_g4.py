"""Encode every decoder linear of a Wanda Gemma 4 31B model with DELTA4-E v2 (`Delta4EFast2(W, pair=2)`,
q/k/v and gate/up fused as in e2e_tc.py), check that each encoded matrix reproduces W bit for bit
through the kernel, and cache the encodings for e2e_g4.py (the encoder needs ~20 GB of scratch GPU
memory on the 43008x5376 gate+up matrix, which does not fit next to a resident 30 GB model).

Bit-exact check: x = 64 one-hot rows (x[b, c0+b] = 1) gives y[b, :] = W[:, c0+b] exactly in fp32,
so C/64 kernel calls (cfg 230841, B = 64) reconstruct all of W; every value must equal W.

  python3 encode_g4.py 50 [60]   -> /data/tmp/gemma4_enc/<sp>/layerNN.pt, results/encode_<sp>.json
"""
import json, os, sys, time

import torch

from g4 import DEV, RESULTS, Ckpt, enc_path, enc_state, fused_groups, load_fused, log, model_dir, text_config
from d4tc import Delta4EFast2, ext


@torch.no_grad()
def exact(m, W):
    R, C = W.shape
    cfg = 230841 if m.pair == 2 else 220841
    eye = torch.eye(64, dtype=torch.bfloat16, device=DEV)
    bad = 0
    for c0 in range(0, C, 64):
        x = torch.zeros(64, C, dtype=torch.bfloat16, device=DEV)
        x[:, c0:c0 + 64] = eye
        y = m.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
        bad += int((y.t() != W[:, c0:c0 + 64].float()).sum())
    return bad


def main():
    ext()
    cfg = text_config()
    for sp in sys.argv[1:] or ["50", "60"]:
        ck = Ckpt(model_dir(sp))
        os.makedirs(os.path.dirname(enc_path(sp, 0)), exist_ok=True)
        rows, t0 = [], time.time()
        for li in range(cfg.num_hidden_layers):
            out = {}
            for g, parts in fused_groups(cfg, li):
                W = load_fused(ck, li, parts)
                R, C = W.shape
                RB = R // 64
                ok64 = R % 64 == 0 and C % 64 == 0
                pair = 2 if ok64 and RB % 2 == 0 else 1
                t = time.time()
                m = Delta4EFast2(W, pair=pair)
                te = time.time() - t
                bad = exact(m, W)
                x = torch.randn(17, C, dtype=torch.bfloat16, device=DEV)
                ref = x.float() @ W.float().T
                y = m.mm(x, cfg=271142 if pair == 2 else 81142, ksplit=1, out_dtype=torch.float32)
                err = float((y - ref).abs().max() / (ref.abs().max() + 1e-6))
                r = dict(layer=li, group=g, shape=[R, C], mult64=ok64, rb_even=RB % 2 == 0, pair=pair, nnz=m.nnz,
                         bytes=m.bytes, effd=m.effd(), nexp=m.nexp, nexc=m.nexc, maxt=m.maxt, mismatches=bad,
                         rand_err=err, enc_s=te)
                rows.append(r)
                if bad or err > 1e-2 or pair != 2:
                    log(f"!! L{li} {g} {R}x{C} pair={pair} mismatches={bad} err={err:.1e}")
                out[g] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in enc_state(m).items()}
                del m, W
                torch.cuda.empty_cache()
            torch.save(out, enc_path(sp, li))
            if li % 6 == 0 or li == cfg.num_hidden_layers - 1:
                tot = sum(r["bytes"] for r in rows)
                log(f"{sp}% layer {li + 1}/{cfg.num_hidden_layers}: {tot / 2 ** 30:.2f} GiB so far, "
                    f"mismatches {sum(r['mismatches'] for r in rows)}, {time.time() - t0:.0f}s")
        dense = sum(r["shape"][0] * r["shape"][1] * 2 for r in rows)
        tot = sum(r["bytes"] for r in rows)
        summ = dict(sp=sp, matrices=len(rows), all_mult64=all(r["mult64"] for r in rows),
                    all_pair2=all(r["pair"] == 2 for r in rows), total_mismatches=sum(r["mismatches"] for r in rows),
                    max_rand_err=max(r["rand_err"] for r in rows), dense_gib=dense / 2 ** 30, enc_gib=tot / 2 ** 30,
                    effd=tot / dense, patches=sum(r["nexc"] for r in rows), max_nexp=max(r["nexp"] for r in rows))
        log("summary:", json.dumps(summ))
        json.dump(dict(summary=summ, rows=rows), open(f"{RESULTS}/encode_{sp}.json", "w"), indent=0)


if __name__ == "__main__":
    main()
