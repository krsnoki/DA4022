import os, subprocess
D = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([f"{D}/bench_spinfer_e", "/data/tmp/mats/w60_o_4096x4096.fp16", "4096", "4096", "8,64", "1,4"],
                   capture_output=True, text=True, timeout=1200, env=dict(os.environ, DBG="1", **({"MAX2304": "1"} if os.environ.get("M2304") else {})))
print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if l.startswith(("M=", "RESULT", "DBG", "  C[")) or "rror" in l))
