"""Run bench_spinfer_e on every exported matrix (GPU node)."""
import glob, os, subprocess
D = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob("/data/tmp/mats/w*_*.fp16")):
    M, K = map(int, f.rsplit("_", 1)[1].split(".")[0].split("x"))
    print("==", os.path.basename(f), flush=True)
    r = subprocess.run([f"{D}/bench_spinfer_e", f, str(M), str(K), "8,16,32,64", "1,2,3,4,5,6,7"],
                       capture_output=True, text=True, timeout=3000, env=dict(os.environ, MAX2304="1"))
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith(("M=", "RESULT", "SKIP", "usage", "unsupported", "read")) or "rror" in line:
            print(line, flush=True)
