"""Builds docs/KERNEL_PROFILING.md from the extracted results (no GPU work, small files only).
Inputs: compare/results_full_<matrix>.md (extract_full.py), compare/results_main.md tables kept in the doc header,
e2e/out/percall.json + percall.md (nsys per-call), e2e/out/breakdown_<sp>.json/.md (in-model per-op),
e2e/out/e2e_tc_<sp>.log (tokens/s).   python3 build_kernel_doc.py <sec34.md> > ../../../docs/KERNEL_PROFILING.md"""
import json, os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(H, "..", "e2e", "out")
sys.argv, SEC34 = [sys.argv[0], "none"], open(sys.argv[1]).read()
exec(open(os.path.join(H, "summarize_full.py")).read().split("if sys.argv[1]")[0])

run = lambda *a: subprocess.run([sys.executable, os.path.join(H, "summarize_full.py"), *a], capture_output=True, text=True).stdout
NCU_SUMMARY, APPENDIX = run("summary"), run("appendix")

ncu = {}
for m, _ in MATS:
    for sec, cfg, hdr, rows in sections(load(m)):
        if sec.startswith("Roofline"):
            for r in rows:
                ncu[(m, cfg[0], cfg[1], r[0])] = float(r[1])
pc = {tuple(k.split("|")): v for k, v in json.load(open(os.path.join(E, "percall.json"))).items()}
bd = {sp: json.load(open(os.path.join(E, f"breakdown_{sp}.json"))) for sp in ("50", "60")}
OPM = {"qkv": "qkv", "o": "o_proj", "gateup": "gateup", "down": "down"}
OURS, SPI, SPE, CUB, ZIP = "ours (DELTA4-E)", "SpInfer", "SpInfer-E", "cuBLAS bf16", "ZipGEMM (dense)"


def layer_ncu():
    out = ["| Wanda | B | ours µs (4 matrices) | vs SpInfer | vs SpInfer-E | vs cuBLAS | vs ZipGEMM (dense) |",
           "|---|---|---|---|---|---|---|"]
    for sp in ("50", "60"):
        for B in (1, 8, 16, 32, 64):
            ours = [ncu.get((m, sp, B, OURS)) for m, _ in MATS]
            cells = []
            for lib in (SPI, SPE, CUB, ZIP):
                t = [ncu.get((m, sp, B, lib)) for m, _ in MATS]
                pr = [(a, b) for a, b in zip(ours, t) if a and b]
                cells.append("—" if not pr else f"{sum(b for _, b in pr) / sum(a for a, _ in pr):.2f}×" + ("" if len(pr) == 4 else f" ({len(pr)}/4)"))
            out.append(f"| {sp} % | {B} | {sum(x for x in ours if x):.1f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def regimes():
    out = ["| Wanda | B | matrix | cuBLAS: in model | ncu | nsys flushed | ours: in model | ncu | nsys flushed | SpInfer: ncu | nsys flushed |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "—" if not v else f"{v:.1f}"
    for sp in ("50", "60"):
        for B in (16, 32, 64):
            for m, _ in MATS:
                d = bd[sp]["dense"][str(B)][OPM[m]] * 1e3 / 36
                e = bd[sp]["delta4e"][str(B)][OPM[m]] * 1e3 / 36
                p = pc.get((sp, m, str(B)), {})
                out.append(f"| {sp} % | {B} | {m} | {d:.1f} | {f(ncu.get((m, sp, B, CUB)))} | {f(p.get('cublas'))} | {e:.1f} | "
                           f"{f(ncu.get((m, sp, B, OURS)))} | {f(p.get('ours'))} | {f(ncu.get((m, sp, B, SPI)))} | {f(p.get('spinfer'))} |")
    return "\n".join(out)


def in_model_ratio():
    out = ["| Wanda | B | qkv | o_proj | gate+up | down | all four | whole step (GPU time) |", "|---|---|---|---|---|---|---|---|"]
    for sp in ("50", "60"):
        for B in ("1", "4", "16", "32", "64"):
            d, e = bd[sp]["dense"][B], bd[sp]["delta4e"][B]
            c = [f"{d[o] / e[o]:.2f}×" for o in ("qkv", "o_proj", "gateup", "down")]
            s = lambda x: sum(x[o] for o in ("qkv", "o_proj", "gateup", "down"))
            out.append(f"| {sp} % | {B} | " + " | ".join(c) + f" | {s(d) / s(e):.2f}× | {sum(d.values()) / sum(e.values()):.2f}× |")
    return "\n".join(out)


def tokens():
    out = ["| B | dense ms/step (tok/s) | ours 50 % ms/step (tok/s) | speed-up | ours 60 % ms/step (tok/s) | speed-up |", "|---|---|---|---|---|---|"]
    st = {}
    for sp in ("50", "60"):
        for ln in open(os.path.join(E, f"e2e_tc_{sp}.log")):
            m = re.match(r"\s+(dense|fast2p)\s+B=\s*(\d+):\s+([\d.]+) ms/step\s+([\d.]+) tok/s", ln)
            if m:
                st[(sp, m.group(1), int(m.group(2)))] = (float(m.group(3)), float(m.group(4)))
    for B in (1, 4, 16, 32, 64):
        d = st[("50", "dense", B)]
        a, b = st[("50", "fast2p", B)], st[("60", "fast2p", B)]
        out.append(f"| {B} | {d[0]:.2f} ({d[1]:.0f}) | {a[0]:.2f} ({a[1]:.0f}) | {d[0] / a[0]:.2f}× | {b[0]:.2f} ({b[1]:.0f}) | "
                   f"{st[('60', 'dense', B)][0] / b[0]:.2f}× |")
    return "\n".join(out)


percall = open(os.path.join(E, "percall.md")).read()
bd_tab = lambda sp: re.split(r"\nTop kernels", open(os.path.join(E, f"breakdown_{sp}.md")).read())[0].replace("#### ", "##### ")
TPL = open(os.path.join(H, "kernel_doc_template.md")).read()
for k, v in {"SEC34": SEC34.strip(), "NCU_SUMMARY": NCU_SUMMARY.strip(), "LAYER_NCU": layer_ncu(), "PERCALL": percall.strip(),
             "REGIMES": regimes(), "IN_MODEL_RATIO": in_model_ratio(), "TOKENS": tokens(), "BD50": bd_tab("50").strip(),
             "BD60": bd_tab("60").strip(), "APPENDIX": APPENDIX.strip()}.items():
    TPL = TPL.replace("{{" + k + "}}", v)
print(TPL)
