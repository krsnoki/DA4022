import sys, time, torch
sys.path.insert(0, "/home/user/project/delta4")
t=time.time()
from d4tc import ext, Delta4EFast2
ext()
print(torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).multi_processor_count, torch.cuda.mem_get_info(), "ext", time.time()-t)
import os; print(os.cpu_count(), open("/proc/meminfo").read().split("\n")[:3])
W = torch.randn(512, 1024, device="cuda").bfloat16() * (torch.rand(512, 1024, device="cuda") > 0.5)
m = Delta4EFast2(W, pair=2); x = torch.randn(8, 1024, device="cuda").bfloat16()
print((m.mm(x, cfg=271142, ksplit=1, out_dtype=torch.float32) - x.float() @ W.float().T).abs().max())
