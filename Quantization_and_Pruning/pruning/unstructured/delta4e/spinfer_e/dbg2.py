import os, subprocess
os.environ["M2304"] = "1"
D = os.path.dirname(os.path.abspath(__file__))
exec(open(f"{D}/dbg_spinfer_e.py").read())
