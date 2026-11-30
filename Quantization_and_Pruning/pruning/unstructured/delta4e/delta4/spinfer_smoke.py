import os, subprocess
SPI = "/data/baselines/SpInfer"
env = dict(os.environ, LD_LIBRARY_PATH=f"{SPI}/build:" + os.environ.get("LD_LIBRARY_PATH", ""))
r = subprocess.run([f"{SPI}/kernel_benchmark/spmm_test", "4096", "4096", "16", "50", "3"], capture_output=True, text=True, env=env, timeout=900)
print(r.stdout[-2500:]); print(r.stderr[-1500:])
