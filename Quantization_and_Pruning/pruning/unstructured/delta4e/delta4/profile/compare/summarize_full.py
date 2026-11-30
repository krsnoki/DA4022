"""Summaries + cleaned appendix from results_full_<matrix>.md (extract_full.py output).
  python3 summarize_full.py summary   -> per-matrix ncu main-kernel time / DRAM bytes / DRAM % tables
  python3 summarize_full.py appendix  -> all four full tables, columns that are zero everywhere in a table dropped"""
import os, re, sys
D = os.path.dirname(os.path.abspath(__file__))
MATS = [("qkv", "qkv 6144×4096"), ("o", "o_proj 4096×4096"), ("gateup", "gate+up 24576×4096"), ("down", "down 4096×12288")]
LIBS = ["ours (DELTA4-E)", "SpInfer", "SpInfer-E", "Flash-LLM", "cuBLAS bf16", "ZipGEMM (dense)"]

def sections(txt):
    """yield (section title, config, header, rows)"""
    sec = cfg = None; hdr = None; rows = []
    for ln in txt.splitlines() + [""]:
        if ln.startswith("### "):
            sec = ln[4:].strip()
        m = re.match(r"\*\*Wanda (\d+) %, batch (\d+)\*\*", ln)
        if m:
            cfg = (m.group(1), int(m.group(2)))
        if ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if hdr is None: hdr = cells
            elif not set(ln) <= set("|-"): rows.append(cells)
        elif hdr is not None:
            yield sec, cfg, hdr, rows
            hdr, rows = None, []

def load(m):
    f = os.path.join(D, f"results_full_{m}.md")
    return open(f).read() if os.path.exists(f) else ""

if sys.argv[1] == "summary":
    for m, title in MATS:
        data = {}
        for sec, cfg, hdr, rows in sections(load(m)):
            for r in rows:
                if sec.startswith("Roofline"):
                    data.setdefault(cfg, {}).setdefault(r[0], {}).update(t=float(r[1]), mb=float(r[2]))
                if sec.startswith("Memory"):
                    data.setdefault(cfg, {}).setdefault(r[0], {}).update(pct=float(r[3]))
        if not data: continue
        print(f"\n#### {title}: main-kernel time µs (ncu, base clocks) · DRAM read MB · DRAM % of peak\n")
        print("| Wanda | B | " + " | ".join(LIBS) + " |\n|---|---|" + "---|" * len(LIBS))
        for cfg in sorted(data):
            cells = []
            for l in LIBS:
                v = data[cfg].get(l)
                cells.append("—" if not v else f"{v['t']:.1f} · {v['mb']:.1f} · {v.get('pct', 0):.0f}%")
            print(f"| {cfg[0]} % | {cfg[1]} | " + " | ".join(cells) + " |")
else:
    for m, title in MATS:
        txt = load(m)
        if not txt: continue
        out, sec_seen = [], None
        print(f"\n### A.{[x[0] for x in MATS].index(m) + 1} {title}\n")
        for sec, cfg, hdr, rows in sections(txt):
            if sec != sec_seen:
                print(f"\n#### {sec}\n"); sec_seen = sec
            keep = [i for i in range(len(hdr)) if i == 0 or any(r[i] not in ("0.0", "0.00", "0") for r in rows if i < len(r))]
            print(f"**Wanda {cfg[0]} %, batch {cfg[1]}**\n")
            print("| " + " | ".join(hdr[i] for i in keep) + " |")
            print("|" + "---|" * len(keep))
            for r in rows:
                print("| " + " | ".join(r[i] for i in keep if i < len(r)) + " |")
            print()
