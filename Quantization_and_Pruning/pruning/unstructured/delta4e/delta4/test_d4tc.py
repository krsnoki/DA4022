"""Correctness of the tiled DELTA4 tensor-core matmul against fp32 x @ W^T, every config,
edge cases (empty rows / tiles, big gaps, dense, 2:4, odd batch sizes, split-K).

  python3 test_d4tc.py
"""
import os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d4tc import Delta4Tiled, ext

torch.manual_seed(0)
CFGS = [130, 141, 230, 241, 430, 431, 830, 831, 1621, 1631, 3221,
        20142, 20133, 20242, 20233, 20432, 20422, 20822, 20831,
        70142, 70242, 70442, 70841, 70832]   # 10000+ (old warp-specialized) need -DD4TC_ALL


def cases():
    g = lambda R, C, s: torch.randn(R, C, device="cuda").bfloat16() * (torch.rand(R, C, device="cuda") >= s)
    yield "dense 128x256", g(128, 256, 0.0)
    yield "50% 1024x4096", g(1024, 4096, 0.5)
    yield "70% 512x2048", g(512, 2048, 0.7)
    yield "99% 256x4096 (big gaps)", g(256, 4096, 0.99)
    yield "all zero 64x128", torch.zeros(64, 128, device="cuda", dtype=torch.bfloat16)
    W = g(320, 1024, 0.5)
    W[::7] = 0
    W[3] = torch.randn(1024, device="cuda").bfloat16()
    W[5] = 0; W[5, 1023] = 1
    W[9] = 0; W[9, 0] = 1
    W[64:128, 128:256] = 0                                   # an empty tile
    yield "mixed rows 320x1024", W
    yield "2:4 like 256x1024", (g(256, 1024, 0.0).view(256, -1, 4) * torch.tensor([1, 0, 1, 0], device="cuda")).view(256, 1024).bfloat16()


def main():
    ext()
    fails = 0
    for name, W in cases():
        M = Delta4Tiled(W)
        line = []
        for B in (1, 3, 8, 17, 64, 200):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in CFGS:
                if cfg >= 10000 and W.shape[0] % 128:
                    continue
                for ks in (1, 3):
                    try:
                        y = M.mm(x, cfg=cfg, ksplit=ks, out_dtype=torch.float32)
                        err = (y - ref).abs().max().item() / scale
                        ok = err < 1e-2 and bool(torch.isfinite(y).all())
                    except Exception as ex:
                        if "too large" in str(ex):
                            continue
                        err, ok = float("nan"), False
                        print(f"   B={B} cfg={cfg} ks={ks} raised {type(ex).__name__}: {str(ex)[:150]}", flush=True)
                    if not ok:
                        fails += 1
                        line.append(f"B{B}/c{cfg}/k{ks}:{err:.1e}")
        print(f"{name:<26} effd={M.effd():.3f} nnz={M.nnz} padded={M.padded}  "
              + ("all ok" if not line else "FAIL " + " ".join(line[:8])), flush=True)
    print("ALL PASSED" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__" and not {"E", "R", "E2", "D", "F"} & set(sys.argv):
    main()


# ---------------- DELTA4-E (exponent codebook) ----------------
def limit_exponents(W, n=11):
    """Same matrix, exponents folded onto n consecutive values (like real pruned weights)."""
    b = W.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (b >> 7) & 0xFF
    e2 = torch.where(e == 0, 0, 120 + e % n)
    b2 = (b & 0x807F) | (e2 << 7)
    return torch.where(b2 >= 2 ** 15, b2 - 2 ** 16, b2).to(torch.int16).view(torch.bfloat16)


def main_e():
    from d4tc import Delta4ETiled
    fails = 0
    for name, W in list(cases()) + [("20 exponents 512x2048", limit_exponents(cases.__wrapped__() if False else
                                       torch.randn(512, 2048, device="cuda").bfloat16() * (torch.rand(512, 2048, device="cuda") >= 0.5), 20))]:
        if not name.startswith("20 exponents"):
            W = limit_exponents(W)
        M = Delta4ETiled(W)
        M4 = Delta4Tiled(W)
        bad = []
        for B in (1, 3, 8, 17, 64):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in (30142, 30133, 30242, 30233, 30432, 30422, 30822, 30831, 71142, 71242, 71442, 71841, 71832):
                try:
                    y = M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
                    y4 = M4.mm(x, cfg=cfg - (1000 if cfg >= 70000 else 10000), ksplit=1, out_dtype=torch.float32)
                except Exception as ex:
                    if "too large" in str(ex):
                        continue
                    bad.append(f"B{B}/c{cfg}:{type(ex).__name__}")
                    continue
                err = (y - ref).abs().max().item() / scale
                # same dense tile -> same tensor-core sums; only atomic flush order may differ
                same = (y - y4).abs().max().item() / scale
                if not (err < 1e-2 and same < 1e-5 and bool(torch.isfinite(y).all())):
                    bad.append(f"B{B}/c{cfg}:err{err:.1e}/vsD4 {same:.1e}")
        fails += len(bad)
        print(f"E {name:<24} effd={M.effd():.3f} (DELTA4 {M4.effd():.3f}) exps={M.nexp} patched={M.nexc}  "
              + ("all ok" if not bad else "FAIL " + " ".join(bad[:6])), flush=True)
    print("E ALL PASSED" if fails == 0 else f"E {fails} FAILURES")
    return fails


if __name__ == "__main__" and "E" in sys.argv and "E2" not in sys.argv:
    sys.exit(1 if main_e() else 0)


# ---------------- register-decode kernel (banded DELTA4-E) ----------------
RG = [40143, 40134, 40243, 41232, 40432, 41432, 40822, 40832, 41822]


def main_rg():
    from d4tc import Delta4EBanded
    fails = 0
    mats = [(n, limit_exponents(W)) for n, W in cases()]
    mats.append(("20 exponents 512x2048", limit_exponents(
        torch.randn(512, 2048, device="cuda").bfloat16() * (torch.rand(512, 2048, device="cuda") >= 0.5), 20)))
    for name, W in mats:
        M = Delta4EBanded(W)
        bad = []
        for B in (1, 3, 8, 17, 64, 100):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in RG:
                if (cfg // 1000) % 10 == 1 and B < 9:
                    pass
                try:
                    y = M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
                except Exception as ex:
                    if "too large" in str(ex):
                        continue
                    bad.append(f"B{B}/c{cfg}:{type(ex).__name__}:{str(ex)[:60]}")
                    continue
                err = (y - ref).abs().max().item() / scale
                if not (err < 1e-2 and bool(torch.isfinite(y).all())):
                    bad.append(f"B{B}/c{cfg}:err{err:.1e}")
        fails += len(bad)
        print(f"RG {name:<24} effd={M.effd():.3f} exps={M.nexp} patched={M.nexc}  "
              + ("all ok" if not bad else "FAIL " + " ".join(bad[:6])), flush=True)
    print("RG ALL PASSED" if fails == 0 else f"RG {fails} FAILURES")
    return fails


if __name__ == "__main__" and "R" in sys.argv:
    sys.exit(1 if main_rg() else 0)


# ---------------- DELTA4-E2 (2-bit position codes) ----------------
E2CFG = [50142, 50133, 50242, 50233, 50432, 50422, 50822, 50831]


def main_e2():
    from d4tc import Delta4E2Tiled
    fails = 0
    mats = [(n, limit_exponents(W)) for n, W in cases()]
    mats.append(("20 exponents 512x2048", limit_exponents(
        torch.randn(512, 2048, device="cuda").bfloat16() * (torch.rand(512, 2048, device="cuda") >= 0.5), 20)))
    for name, W in mats:
        M = Delta4E2Tiled(W)
        bad = []
        for B in (1, 3, 8, 17, 64):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in E2CFG:
                try:
                    y = M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
                except Exception as ex:
                    if "too large" in str(ex):
                        continue
                    bad.append(f"B{B}/c{cfg}:{type(ex).__name__}:{str(ex)[:60]}")
                    continue
                err = (y - ref).abs().max().item() / scale
                if not (err < 1e-2 and bool(torch.isfinite(y).all())):
                    bad.append(f"B{B}/c{cfg}:err{err:.1e}")
        fails += len(bad)
        print(f"E2 {name:<24} effd={M.effd():.3f} exps={M.nexp} patched={M.nexc}  "
              + ("all ok" if not bad else "FAIL " + " ".join(bad[:6])), flush=True)
    print("E2 ALL PASSED" if fails == 0 else f"E2 {fails} FAILURES")
    return fails


if __name__ == "__main__" and "E2" in sys.argv:
    sys.exit(1 if main_e2() else 0)


# ---------------- dense exponent-coded matrix (LM head format) ----------------
def main_dense():
    from d4tc import Delta4EDense
    fails = 0
    g = lambda R, C: torch.randn(R, C, device="cuda").bfloat16()
    mats = [("dense 11 exps 512x1024", limit_exponents(g(512, 1024), 11)),
            ("dense 20 exps 384x2048", limit_exponents(g(384, 2048), 20)),
            ("dense raw randn 256x512", g(256, 512))]
    for name, W in mats:
        M = Delta4EDense(W, chunk_rb=3)
        bad = []
        for B in (1, 5, 8, 33, 64):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in (60142, 60133, 60242, 60233, 60432, 60422, 60822, 60831):
                try:
                    y = M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
                except Exception as ex:
                    if "too large" in str(ex):
                        continue
                    bad.append(f"B{B}/c{cfg}:{type(ex).__name__}")
                    continue
                err = (y - ref).abs().max().item() / scale
                if not (err < 1e-2 and bool(torch.isfinite(y).all())):
                    bad.append(f"B{B}/c{cfg}:err{err:.1e}")
        fails += len(bad)
        print(f"D {name:<26} bytes/dense={M.effd():.3f} exps={M.nexp} patched={M.nexc}  "
              + ("all ok" if not bad else "FAIL " + " ".join(bad[:6])), flush=True)
    print("D ALL PASSED" if fails == 0 else f"D {fails} FAILURES")
    return fails


if __name__ == "__main__" and "D" in sys.argv:
    sys.exit(1 if main_dense() else 0)


# ---------------- DELTA4-E fast (swizzled positions, window codebook) ----------------
def main_fast():
    from d4tc import Delta4EFast, Delta4EFast2
    fails = 0
    fails += _fast_suite(Delta4EFast, (80142, 80133, 80242, 80233, 80432, 80422, 80822, 80831, 74142, 74242, 74442, 74841, 74832), "F")
    fails += _fast_suite(Delta4EFast2, (81142, 81133, 81242, 81233, 81432, 81822, 77142, 77242, 77442, 77841, 77832, 220841, 220831, 220442), "F2")
    fails += _fast_suite(lambda W: Delta4EFast2(W, pair=True), (78242, 78442, 78841, 79841, 78461, 78481, 78861, 78881,
                                                                 78462, 78862, 79861, 79881, 230841, 230831, 230861, 230442, 244841, 245861, 246861, 244442, 262041, 266041, 262141, 266141, 266241, 262241, 271142, 271133, 271242, 271233, 271432), "FP")
    fails += _fast_suite(lambda W: Delta4EFast2(W, pair=2), (633841, 634841, 634861, 633831, 634442, 633442), "F5")
    print("F ALL PASSED" if fails == 0 else f"F {fails} FAILURES")
    return fails


def _fast_suite(cls, cfgs, tag):
    fails = 0
    mats = [(n, limit_exponents(W)) for n, W in cases()]
    mats.append(("20 exponents 512x2048", limit_exponents(
        torch.randn(512, 2048, device="cuda").bfloat16() * (torch.rand(512, 2048, device="cuda") >= 0.5), 20)))
    for name, W in mats:
        try:
            M = cls(W)
        except AssertionError as ex:
            print(f"{tag} {name:<24} skipped ({ex})", flush=True)
            continue
        bad = []
        for B in (1, 3, 8, 17, 64):
            x = torch.randn(B, W.shape[1], device="cuda").bfloat16()
            ref = x.float() @ W.float().T
            scale = ref.abs().max().item() + 1e-6
            for cfg in cfgs:
                if W.shape[0] % 64:
                    continue
                try:
                    y = M.mm(x, cfg=cfg, ksplit=1, out_dtype=torch.float32)
                except Exception as ex:
                    if "too large" in str(ex):
                        continue
                    bad.append(f"B{B}/c{cfg}:{type(ex).__name__}:{str(ex)[:50]}")
                    continue
                err = (y - ref).abs().max().item() / scale
                if not (err < 1e-2 and bool(torch.isfinite(y).all())):
                    bad.append(f"B{B}/c{cfg}:err{err:.1e}")
        fails += len(bad)
        print(f"{tag} {name:<24} effd={M.effd():.3f} exps={M.nexp} patched={M.nexc}  "
              + ("all ok" if not bad else "FAIL " + " ".join(bad[:6])), flush=True)
    return fails


def main_v3():
    """Rejected decoders v3 (DELTA4E.md 5.16) and v4 (5.17): needs the full build, `D4TC_ALL=1 python3 test_d4tc.py V3`."""
    from d4tc import Delta4EFast2, Delta4EFast3
    fails = _fast_suite(lambda W: Delta4EFast3(W), (371142, 371133, 371242, 371233, 371432, 378242, 378442, 378432,
                                                   378841, 330841, 330831, 330861), "F3")
    fails += _fast_suite(lambda W: Delta4EFast2(W, pair=2), (471142, 471133, 471242, 471432, 478242, 478442,
                                                             430841, 430861), "F7")
    from d4tc import Delta4EBal   # v4 balanced partition (DELTA4E.md 5.17, rejected)
    fails += _fast_suite(lambda W: Delta4EBal(W), (571142, 571133, 571242, 571233, 571432, 578242, 578442, 578432,
                                                 578841, 530841, 530831, 530861, 530442, 733841, 734841, 734861,
                                                 734442, 733442), "F4")
    print("V3 ALL PASSED" if fails == 0 else f"V3 {fails} FAILURES")
    return fails


if __name__ == "__main__" and "V3" in sys.argv:
    sys.exit(1 if main_v3() else 0)


if __name__ == "__main__" and "F" in sys.argv:
    sys.exit(1 if main_fast() else 0)
