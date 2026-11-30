"""Full-depth (60-layer) dense vs compressed e2e on the full bare-metal card: runs gemma4_31b/e2e_g4.py unchanged
(fast2p candidates incl. v5 63xxxx), only redirecting its result JSON to fullcard/results and
setting the xq/bal flags on restored cached encodings.
  python3 e2e_full_g4.py 50 --layers 60 --dense   -> fullcard/results/e2e_50_L60_dense.json
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import e2e_g4
e2e_g4.RESULTS = os.path.join(HERE, "results")
# encode_g4.py's cached encodings predate d4tc's xq / bal flags (v3 / balanced variants); they were encoded with the
# defaults (xq=False, bal=False), so restore them with those values.
_restore = e2e_g4.enc_restore
def _enc_restore(state):
    m = _restore(state)
    m.xq, m.bal = False, False
    return m
e2e_g4.enc_restore = _enc_restore
if __name__ == "__main__":
    e2e_g4.main()
