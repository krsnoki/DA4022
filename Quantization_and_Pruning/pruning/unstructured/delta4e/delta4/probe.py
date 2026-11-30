"""Probe what the GPU slice allows: Nsight Compute counters, and PyTorch 2:4 sparse backends."""
import subprocess, sys, os

import torch

print("torch", torch.__version__, "cusparselt available:", torch.backends.cusparselt.is_available(),
      "version:", torch.backends.cusparselt.version() if torch.backends.cusparselt.is_available() else None, flush=True)

from torch.sparse import to_sparse_semi_structured, SparseSemiStructuredTensor
W = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
W = (W.view(4096, -1, 4) * torch.tensor([1, 0, 1, 0], device="cuda", dtype=torch.bfloat16)).view(4096, 4096)
x = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda")
for force_cutlass in (False, True):
    SparseSemiStructuredTensor._FORCE_CUTLASS = force_cutlass
    try:
        Ws = to_sparse_semi_structured(W)
        y = torch.nn.functional.linear(x, Ws)
        ref = torch.nn.functional.linear(x, W)
        print(f"2:4 {'CUTLASS' if force_cutlass else 'cuSPARSELt'}: {type(Ws).__name__} ok, rel err",
              ((y.float() - ref.float()).norm() / ref.float().norm()).item(), flush=True)
    except Exception as ex:
        print(f"2:4 {'CUTLASS' if force_cutlass else 'cuSPARSELt'} failed: {type(ex).__name__}: {str(ex)[:200]}", flush=True)

# Nsight Compute: profile one tiny kernel
r = subprocess.run(["ncu", "--metrics", "dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum",
                    "-c", "1", sys.executable, "-c",
                    "import torch; a=torch.ones(1<<24,device='cuda'); b=a*2; torch.cuda.synchronize()"],
                   capture_output=True, text=True)
print("ncu rc", r.returncode)
print(r.stdout[-1500:])
print(r.stderr[-800:])
