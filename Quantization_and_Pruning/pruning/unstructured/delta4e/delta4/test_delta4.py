"""Correctness tests for the DELTA4 encoder and every kernel variant, on edge cases:
empty rows, very short and very long rows, gaps > 16 (padding), rows not aligned to the
warp step, R not a multiple of the warps per block, odd C, fully dense and fully empty.

  python3 test_delta4.py
"""
import os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta4 import VARIANTS, Delta4Matrix, ext

torch.manual_seed(0)


def ref(W, x):
    return W.float() @ x.float()


def cases():
    g = lambda R, C, s: torch.randn(R, C, device="cuda").bfloat16() * (torch.rand(R, C, device="cuda") >= s)
    yield "dense 300x512", g(300, 512, 0.0)
    yield "50% 4096x4096", g(4096, 4096, 0.5)
    yield "70% 1024x4096", g(1024, 4096, 0.7)
    yield "95% 777x3000", g(777, 3000, 0.95)
    yield "99% 513x8192 (big gaps)", g(513, 8192, 0.99)
    yield "all zero 64x256", torch.zeros(64, 256, device="cuda", dtype=torch.bfloat16)
    W = g(1000, 2048, 0.5)
    W[::7] = 0                                     # empty rows
    W[3, :] = torch.randn(2048, device="cuda").bfloat16()  # one fully dense row
    W[5, :] = 0; W[5, 2047] = 1                    # single element at the very end
    W[9, :] = 0; W[9, 0] = 1                       # single element at the start
    yield "mixed rows 1000x2048", W
    W = torch.zeros(37, 4096, device="cuda", dtype=torch.bfloat16)
    lens = torch.randint(0, 4096, (37,))
    for i, n in enumerate(lens):                   # rows of random length -> unbalanced
        W[i, torch.randperm(4096, device="cuda")[:n]] = torch.randn(int(n), device="cuda").bfloat16()
    yield "random row lengths 37x4096", W
    yield "odd C 129x1001", g(129, 1001, 0.6)
    yield "2:4 like 512x4096", (g(512, 4096, 0.0).view(512, -1, 4) * torch.tensor([1, 0, 1, 0], device="cuda")).view(512, 4096).bfloat16()


def main():
    ext()
    fails = 0
    for name, W in cases():
        R, C = W.shape
        M = Delta4Matrix(W)
        x = torch.randn(C, device="cuda").bfloat16()
        yr = ref(W, x)
        scale = yr.abs().max().item() + 1e-6
        line = []
        for v, vname in VARIANTS.items():
            try:
                y = M.matvec(x, v).float()
                err = (y - yr).abs().max().item() / scale
                ok = err < 2e-2 and torch.isfinite(y).all().item()
            except Exception as ex:
                err, ok = float("nan"), False
                print(f"   variant {v} raised {type(ex).__name__}: {str(ex)[:100]}")
            fails += not ok
            line.append(f"{v}:{'ok' if ok else 'FAIL'}({err:.0e})")
        print(f"{name:<28} effd={M.effd():.3f} pad={M.pad_values}  " + " ".join(line), flush=True)
    print("ALL PASSED" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
