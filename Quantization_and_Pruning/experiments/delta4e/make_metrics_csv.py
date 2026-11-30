"""Write Performance_Metrics/results/delta4e.csv (shared result schema) from the raw result JSONs.

Usage, from the repository root:   python3 Quantization_and_Pruning/experiments/delta4e/make_metrics_csv.py

Rows:
  - DELTA4-E (our extension), batch 1-64, Qwen3-8B and Gemma 4 31B at Wanda 50 / 60 %: one `-dense` baseline row
    (dense bf16 cuBLAS on the same pruned checkpoint, same session) and one `-delta4e` row per batch size;
  - DELTA4 (the original batch-1 format DELTA4-E builds on; phase 1), batch 1, Qwen3-8B at Wanda 50 / 60 / 70 %: `-dense` and `-delta4`;
  - unpruned dense perplexity rows (quality reference only).
Peak memory and energy were not measured per variant and are left empty (see notes).
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METHOD = ROOT / "Quantization_and_Pruning" / "pruning" / "unstructured" / "delta4e"
OUT = ROOT / "Performance_Metrics" / "results" / "delta4e.csv"

SCHEMA = ("experiment_id,paper_id,method,commit,backbone_id,backbone_revision,dataset_id,split,seed,device,"
          "framework_version,dtype,batch_size,input_length,output_length,quality_metric,quality_value,"
          "latency_median_ms,latency_p95_ms,throughput,peak_memory_mb,energy_j,status,notes").split(",")

PAPER = "delta4e"   # paper_id column of the shared schema: our method ID
REV = {"text.qwen3-8b": "b968826d9c46dd6066d109eabc6255188de91218",
       "text.gemma-4-31b": "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"}
FULL = "NVIDIA RTX PRO 6000 Blackwell Server Edition (full card, 188 SMs, 96 GB)"
MIG = "NVIDIA RTX PRO 6000 Blackwell Server Edition (MIG 1g.24gb slice, 46 SMs, 24 GB)"
FW = "torch 2.14.0+cu130; transformers 5.17.0; CUDA 13.3"
QM = "WikiText-2 test perplexity (lower is better)"
PRE = "results produced before import into this repository (no commit)"


def ppl(model, tag):
    p = HERE / "perplexity"
    f = p / "qwen3_8b" / f"{tag}.json" if model == "text.qwen3-8b" else p / "gemma4_31b" / f"ppl_{tag}.json"
    return round(json.loads(f.read_text())["wikitext2_ppl"], 3)


def row(**kw):
    r = dict.fromkeys(SCHEMA, "")
    r.update(paper_id=PAPER, commit="", dataset_id="text.wikitext2.test", split="test", seed="0", dtype="bfloat16",
             quality_metric=QM, framework_version=FW)
    r.update({k: ("" if v is None else v) for k, v in kw.items()})
    return r


def e2e_rows():
    rows = []
    runs = [("text.qwen3-8b", sp, METHOD / "delta4" / "results" / f"e2e_tc_Qwen3-8B-wanda-{sp}_fast2p.json", 1)
            for sp in (50, 60)]
    runs += [("text.gemma-4-31b", sp, METHOD / "gemma4_31b" / "fullcard" / "results" / f"e2e_{sp}_L60_dense.json", 2)
             for sp in (50, 60)]
    for bid, sp, path, plen in runs:
        d = json.loads(path.read_text())
        q = ppl(bid, f"wanda-{sp}")
        if bid == "text.qwen3-8b":
            dense_w, sparse_w = d["dense_gib"], d["sparse_gib"]
            wnote = f"weights (all parameters) {dense_w:.2f} GiB dense vs {sparse_w:.2f} GiB DELTA4-E"
        else:
            dense_w, sparse_w = d["dense_linear_gib"], d["enc_linear_gib"]
            wnote = f"decoder linear weights {dense_w:.2f} GiB dense vs {sparse_w:.2f} GiB DELTA4-E"
        common = ("timing = median of 3 runs, ms per decode step (one CUDA graph replay, synchronized), 2 warm-up "
                  f"steps before capture; greedy decoding; seed = Wanda calibration seed; {wnote}; peak memory "
                  "not measured per variant; energy not_measured")
        for B in d["dense"]:
            ds, ss = d["dense"][B], d["sparse"][B]
            base = f"delta4e-{bid}-wanda{sp}-b{B}"
            rows.append(row(experiment_id=f"{base}-dense", method=f"dense bf16 (cuBLAS) on the Wanda {sp} % checkpoint",
                            backbone_id=bid, backbone_revision=REV[bid], device=FULL, batch_size=B,
                            input_length=plen, output_length=d["steps"], quality_value=q,
                            latency_median_ms=round(ds["ms_step"], 3), throughput=f"{ds['tok_s']:.1f} tok/s",
                            status="partial", notes=f"baseline; {PRE}; {common}"))
            same = ss.get("same_tokens")
            rows.append(row(experiment_id=f"{base}-delta4e", method="DELTA4-E v2 (fast2p), lossless",
                            backbone_id=bid, backbone_revision=REV[bid], device=FULL, batch_size=B,
                            input_length=plen, output_length=d["steps"], quality_value=q,
                            latency_median_ms=round(ss["ms_step"], 3), throughput=f"{ss['tok_s']:.1f} tok/s",
                            status="partial",
                            notes=(f"DELTA4-E (our method), measured locally; speed-up {ss['speedup']:.3f}x vs the dense row; weights "
                                   f"bit-exact, so perplexity = pruned checkpoint; greedy tokens identical to dense "
                                   f"for {same:.1%} of positions (fp32 summation order differs); {PRE}; {common}")))
    return rows


def phase1_rows():
    rows = []
    for sp in (50, 60, 70):
        d = json.loads((METHOD / "delta4" / "results" / f"e2e_Qwen3-8B-wanda-{sp}-fused_rep5.json").read_text())
        q = ppl("text.qwen3-8b", f"wanda-{sp}")
        common = ("batch 1, prompt 'The' (1 token), 100 greedy tokens, CUDA graph, median of 5 repeats; latency derived "
                  "as 1000 / tok/s; seed = Wanda calibration seed; peak memory not measured; energy not_measured")
        base = f"delta4-text.qwen3-8b-wanda{sp}-b1"
        rows.append(row(experiment_id=f"{base}-dense", method=f"dense bf16 (cuBLAS) on the Wanda {sp} % checkpoint",
                        backbone_id="text.qwen3-8b", backbone_revision=REV["text.qwen3-8b"], device=MIG, batch_size=1,
                        input_length=1, output_length=d["ntokens"], quality_value=q,
                        latency_median_ms=round(1000 / d["graph_tps_dense"], 3),
                        throughput=f"{d['graph_tps_dense']:.1f} tok/s", status="reproduced",
                        notes=f"baseline; weights {d['dense_gib']:.2f} GiB; {PRE}; {common}"))
        rows.append(row(experiment_id=f"{base}-delta4", method="DELTA4 (original format DELTA4-E builds on; CUDA-core SpMV, batch 1)",
                        backbone_id="text.qwen3-8b", backbone_revision=REV["text.qwen3-8b"], device=MIG, batch_size=1,
                        input_length=1, output_length=d["ntokens"], quality_value=q,
                        latency_median_ms=round(1000 / d["graph_tps_delta4"], 3),
                        throughput=f"{d['graph_tps_delta4']:.1f} tok/s", status="reproduced",
                        notes=(f"speed-up {d['graph_tps_delta4'] / d['graph_tps_dense']:.2f}x, weights "
                               f"{d['delta4_gib']:.2f} GiB; greedy tokens identical to dense ({d['same_tokens']:.0%}); "
                               f"paper (RTX 4090, Llama2-7B) reports {dict(((50, '1.48x'), (60, '1.79x'), (70, '2.27x')))[sp]}; "
                               f"{PRE}; {common}")))
    return rows


def unpruned_rows():
    rows = []
    for bid, tag in (("text.qwen3-8b", "dense"), ("text.gemma-4-31b", "dense")):
        rows.append(row(experiment_id=f"delta4e-{bid}-unpruned-quality", method="unpruned dense model (quality reference)",
                        backbone_id=bid, backbone_revision=REV[bid], device=FULL if "gemma" in bid else MIG,
                        quality_value=ppl(bid, tag), status="partial",
                        notes=(f"quality only, no runtime measured; WikiText-2 test, 2048-token windows; "
                               f"{PRE}")))
    return rows


if __name__ == "__main__":
    rows = e2e_rows() + phase1_rows() + unpruned_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
