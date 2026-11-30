"""CPU smoke tests for DELTA4-E (Quantization_and_Pruning/pruning/unstructured/delta4e).

Run from the repository root:   python3 -m pytest Quantization_and_Pruning/tests/test_delta4e.py -q

No GPU is needed: the encoder runs on CPU (`device="cpu"`) and `delta4e_ref.decode` is a pure-PyTorch decoder of the
stored format. The GPU kernels are tested separately on sm_120 hardware with `delta4/test_d4tc.py F`.
"""
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

QP = Path(__file__).resolve().parents[1]
ROOT = QP.parent
METHOD = QP / "pruning" / "unstructured" / "delta4e"
sys.path.insert(0, str(METHOD / "delta4"))

from d4tc import Delta4EFast2  # noqa: E402  (importing does not compile the CUDA extension)
from delta4e_ref import decode, effective_density  # noqa: E402

CONFIGS = sorted((QP / "configs" / "delta4e").glob("*.yaml"))
METRICS_CSV = ROOT / "Performance_Metrics" / "results" / "delta4e.csv"
SCHEMA = ("experiment_id,paper_id,method,commit,backbone_id,backbone_revision,dataset_id,split,seed,device,"
          "framework_version,dtype,batch_size,input_length,output_length,quality_metric,quality_value,"
          "latency_median_ms,latency_p95_ms,throughput,peak_memory_mb,energy_j,status,notes").split(",")


def sparse_bf16(rows, cols, sparsity, seed=0, outliers=True):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(rows, cols, generator=g) * 0.02).to(torch.bfloat16)
    w[torch.rand(rows, cols, generator=g) < sparsity] = 0
    if outliers and rows * cols > 16:          # exponents outside any 15-wide window -> exact patches
        w[0, 0], w[1, 3] = 300.0, 1e-30
    return w


def bits(t):
    return t.contiguous().view(torch.int16)


# ---------------------------------------------------------------- lossless round trip
@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.6, 0.7, 0.99])
@pytest.mark.parametrize("pair", [1, 2])
def test_roundtrip_is_bit_exact(sparsity, pair):
    w = sparse_bf16(128, 192, sparsity, seed=int(sparsity * 100) + pair)
    enc = Delta4EFast2(w, pair=pair, device="cpu")
    out = decode(enc)
    assert out.dtype == torch.bfloat16 and out.shape == w.shape
    assert torch.equal(bits(out), bits(w))
    assert enc.nnz == int((w != 0).sum())


def test_patches_are_used_for_out_of_window_exponents():
    w = sparse_bf16(64, 64, 0.5, outliers=True)
    enc = Delta4EFast2(w, device="cpu")
    assert enc.nexc >= 1
    assert torch.equal(bits(decode(enc)), bits(w))


def test_all_zero_matrix():
    w = torch.zeros(128, 128, dtype=torch.bfloat16)
    enc = Delta4EFast2(w, pair=2, device="cpu")
    assert enc.nnz == 0
    assert torch.equal(bits(decode(enc)), bits(w))


def test_negative_zero_and_signs_survive():
    w = sparse_bf16(64, 128, 0.5, outliers=False)
    w[2, 5] = -0.125
    w[3, 9] = 65504.0
    enc = Delta4EFast2(w, device="cpu")
    assert torch.equal(bits(decode(enc)), bits(w))


def test_encoding_is_deterministic():
    w = sparse_bf16(128, 128, 0.5)
    a, b = Delta4EFast2(w, device="cpu"), Delta4EFast2(w, device="cpu")
    assert torch.equal(a.blob, b.blob) and torch.equal(a.toff, b.toff) and torch.equal(a.cb, b.cb)


# ---------------------------------------------------------------- size
@pytest.mark.parametrize("sparsity,lo,hi", [(0.5, 0.49, 0.53), (0.6, 0.39, 0.43), (0.7, 0.29, 0.33)])
def test_effective_density_matches_reported_format(sparsity, lo, hi):
    # Reported on Qwen3-8B: 0.507 / 0.406 / 0.308 of dense bf16 bytes (docs/2_delta4e_tensorcore/DELTA4E.md §4.2)
    w = sparse_bf16(512, 512, sparsity, outliers=False)
    assert lo <= effective_density(Delta4EFast2(w, device="cpu")) <= hi


# ---------------------------------------------------------------- input validation
@pytest.mark.parametrize("shape", [(100, 128), (128, 100)])
def test_rejects_shapes_not_multiple_of_64(shape):
    with pytest.raises(AssertionError):
        Delta4EFast2(torch.zeros(*shape, dtype=torch.bfloat16), device="cpu")


def test_rejects_bad_row_block_grouping():
    with pytest.raises(AssertionError):
        Delta4EFast2(torch.zeros(192, 64, dtype=torch.bfloat16), pair=2, device="cpu")   # 3 row blocks, pair 2


def test_float32_input_is_cast_to_bf16():
    w = sparse_bf16(64, 64, 0.5)
    enc = Delta4EFast2(w.float(), device="cpu")
    assert torch.equal(bits(decode(enc)), bits(w))


# ---------------------------------------------------------------- save / load (no numerical drift)
def test_save_load_roundtrip(tmp_path):
    w = sparse_bf16(128, 256, 0.6)
    enc = Delta4EFast2(w, pair=2, device="cpu")
    state = {k: getattr(enc, k) for k in ("blob", "toff", "cb", "shape", "RB", "KC", "pair", "xq", "bytes")}
    torch.save(state, tmp_path / "enc.pt")
    loaded = SimpleNamespace(**torch.load(tmp_path / "enc.pt", weights_only=False))
    assert torch.equal(bits(decode(loaded)), bits(w))


# ---------------------------------------------------------------- configs and metrics rows
@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_experiment_configs_are_valid(path):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(path.read_text())
    for key in ("experiment_id", "method_id", "method", "backbone_id", "adapted_checkpoint", "format", "runtime",
                "benchmark", "quality"):
        assert key in cfg, f"{path.name}: missing {key}"
    pr = cfg["adapted_checkpoint"]["pruning"]
    assert 0 < pr["sparsity"] < 1 and pr["calibration_seed"] == 0
    assert cfg["format"]["lossless"] is True and cfg["format"]["exponent_window"] == 15
    assert cfg["format"]["position_bits"] + cfg["format"]["value_bits"] == 16
    b = cfg["benchmark"]
    assert b["batch_sizes"] == sorted(b["batch_sizes"]) and all(1 <= x <= 64 for x in b["batch_sizes"])
    assert b["repeats"] >= 3 and b["decode_steps"] > 1
    assert (METHOD / b["runner"]).is_file(), f"runner {b['runner']} not found"
    assert cfg["quality"]["dataset_id"] == "text.wikitext2.test"


def test_there_is_one_config_per_backbone_and_sparsity():
    assert {p.stem for p in CONFIGS} == {"qwen3_8b_wanda50", "qwen3_8b_wanda60", "gemma4_31b_wanda50",
                                         "gemma4_31b_wanda60"}


def test_metrics_csv_follows_the_shared_schema():
    with open(METRICS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and list(rows[0].keys()) == SCHEMA
    ids = [r["experiment_id"] for r in rows]
    assert len(ids) == len(set(ids)), "experiment_id must be unique"
    for r in rows:
        assert r["status"] in {"reproduced", "partial", "approximate", "not reproduced"}
        assert r["energy_j"] == "", "energy was not measured"
        assert r["peak_memory_mb"] == "", "peak memory was not measured per variant"
        for k in ("latency_median_ms", "throughput", "quality_value"):
            assert r[k] != "0", f"{r['experiment_id']}: {k} must be empty, not 0, when unmeasured"
    # every method row has a baseline row with the same backbone, sparsity tag and batch size
    method = [r for r in rows if r["experiment_id"].endswith("-delta4e")]
    base = {r["experiment_id"].rsplit("-", 1)[0] for r in rows if r["experiment_id"].endswith("-dense")}
    assert method and all(r["experiment_id"].rsplit("-", 1)[0] in base for r in method)


# ---------------------------------------------------------------- optional: one real pruned matrix
@pytest.mark.skipif(not os.environ.get("DELTA4E_REAL_CKPT"), reason="set DELTA4E_REAL_CKPT=<pruned checkpoint dir>")
def test_real_pruned_matrix_roundtrip():
    from safetensors import safe_open
    ckpt = Path(os.environ["DELTA4E_REAL_CKPT"])
    name = "model.layers.0.self_attn.o_proj.weight"
    for shard in sorted(ckpt.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            if name in f.keys():
                w = f.get_tensor(name).to(torch.bfloat16)
                break
    enc = Delta4EFast2(w, pair=2, device="cpu")
    assert torch.equal(bits(decode(enc)), bits(w))
