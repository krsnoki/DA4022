"""SM count, clocks and compute capability of the GPU / MIG slice (for peak FLOP/s)."""
import json, subprocess, torch
p = torch.cuda.get_device_properties(0)
q = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,clocks.sm,clocks.max.mem", "--format=csv,noheader"],
                   capture_output=True, text=True).stdout.strip()
info = dict(name=p.name, sms=p.multi_processor_count, cc=f"{p.major}.{p.minor}", mem_gib=p.total_memory / 2**30,
            l2_mb=getattr(p, "L2_cache_size", 0) / 2**20, nvidia_smi=q)
print(json.dumps(info))
json.dump(info, open("/data/delta4/results/gpu_info.json", "w"), indent=1)
