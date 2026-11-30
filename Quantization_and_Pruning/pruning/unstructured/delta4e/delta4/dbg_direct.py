import torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d4tc import Delta4EFast, ext
from test_d4tc import limit_exponents
ext()
torch.manual_seed(0)
W = limit_exponents(torch.randn(1024, 4096, device="cuda").bfloat16() * (torch.rand(1024, 4096, device="cuda") >= 0.5))
M = Delta4EFast(W)
for B, cfgs in ((1, (80142, 85142, 75142)), (16, (80242, 85242, 75242))):
    x = torch.randn(B, 4096, device="cuda").bfloat16()
    ref = (x.float() @ W.float().T)
    for c in cfgs:
        y = M.mm(x, cfg=c, ksplit=1, out_dtype=torch.float32)
        bad = (~torch.isfinite(y)) | ((y - ref).abs() > 0.05 * ref.abs().max())
        rows = bad.any(0).nonzero().flatten()
        print(f"B={B} cfg {c}: bad {int(bad.sum())}/{bad.numel()}  bad row blocks {sorted(set((rows // 64).tolist()))[:20]}", flush=True)
