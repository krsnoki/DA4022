"""Render every figure in results/figures/ from results/data.py.

Usage: python3 Quantization_and_Pruning/experiments/delta4e/make_figures.py      (needs matplotlib, numpy, scipy)

Lines are drawn as monotone cubic (PCHIP) curves through the measured points, so they never overshoot; the dots are
the measurements.
"""
import json
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402

OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
INK, INK2, MUTED, GRID, SURF = "#1f1f1e", "#52514c", "#8a8983", "#ecebe6", "#ffffff"
DENSE = "#a3a29b"                     # dense / cuBLAS: always grey
D50, D60 = "#5598e7", "#104281"       # DELTA4-E: one blue ramp, darker = sparser
BASE = {                              # each baseline keeps its own hue in every figure
    "cuBLAS": DENSE, "ZipGEMM": "#e87ba4", "SpInfer": "#1baf7a", "SpInfer-E": "#008300",
    "Flash-LLM": "#eda100", "DELTA4": "#eb6834",
}
BLUES = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
X = mt.FuncFormatter(lambda v, _: f"{v:.1f}×")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.labelsize": 10, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "legend.frameon": False, "legend.fontsize": 9.5, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.dpi": 200, "savefig.facecolor": SURF,
})


def header(fig, title, subtitle):
    fig.text(0.012, 0.975, title, fontsize=14.5, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.905, subtitle, fontsize=10.2, color=INK2, va="top")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  ", name)


def smooth(ax, xs, ys, color, label=None, lw=2.6, fill_to=None, ms=7, z=3):
    xs, ys = np.array(xs, float), np.array(ys, float)
    lx = np.log2(xs)
    t = np.linspace(lx[0], lx[-1], 200)
    yy = PchipInterpolator(lx, ys)(t)
    ax.plot(2 ** t, yy, color=color, lw=lw, solid_capstyle="round", label=label, zorder=z)
    if fill_to is not None:
        ax.fill_between(2 ** t, fill_to, yy, color=color, alpha=0.07, lw=0, zorder=1)
    ax.scatter(xs, ys, s=ms ** 2, color=color, edgecolor=SURF, linewidth=1.8, zorder=z + 1)


def batch_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.set_xlabel("batch size (sequences decoded together)")
    ax.set_xlim(ticks[0] / 1.25, ticks[-1] * 1.25)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)


# ---------------------------------------------------------------- 0. headline banner
def fig_banner():
    fig = plt.figure(figsize=(12, 2.5))
    tiles = [
        ("1.66×", "faster decoding", "Gemma 4 31B, 60 % sparse,\nvs dense bf16, batch 1"),
        ("2.45×", "smaller weights", "Gemma 4 31B decoder layers,\n54.6 → 22.2 GiB"),
        ("16 bits", "per nonzero", "4-bit position + 12-bit value,\nlossless"),
        ("0", "values changed", "bit-exact vs the pruned\nweights (29.3 B checked)"),
    ]
    w = 1 / len(tiles)
    for i, (big, what, note) in enumerate(tiles):
        ax = fig.add_axes([i * w + 0.008, 0.06, w - 0.016, 0.88])
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, transform=ax.transAxes,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc="#f4f8fe", ec="#d6e5f8", lw=1.2))
        ax.add_patch(Rectangle((0.07, 0.80), 0.10, 0.035, transform=ax.transAxes, color=D50))
        ax.text(0.07, 0.56, big, fontsize=30, fontweight="bold", color=D60, transform=ax.transAxes, va="center")
        ax.text(0.07, 0.33, what, fontsize=12, fontweight="bold", color=INK, transform=ax.transAxes, va="center")
        ax.text(0.07, 0.15, note, fontsize=8.8, color=INK2, transform=ax.transAxes, va="center", linespacing=1.35)
    save(fig, "0_headline.png")


# ---------------------------------------------------------------- 1. end-to-end speed-up
def fig_e2e():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.74, bottom=0.15, wspace=0.12)
    header(fig, "End-to-end decoding is 1.24–1.66× faster than dense",
           "Whole-model decode step (CUDA graphs) vs dense bf16 on the same GPU. Higher is better.")
    for ax, model in zip(axes, D.E2E_SPEEDUP):
        s = D.E2E_SPEEDUP[model]
        ax.axhline(1, color=DENSE, lw=1.6, ls=(0, (4, 3)), zorder=2)
        ax.text(0.85, 1.012, "dense bf16 = 1.0×", color=MUTED, fontsize=8.8, va="bottom")
        smooth(ax, D.BATCH_E2E, s["50 %"], D50, "DELTA4-E, 50 % sparse", fill_to=1)
        smooth(ax, D.BATCH_E2E, s["60 %"], D60, "DELTA4-E, 60 % sparse", fill_to=1)
        for sp in ("50 %", "60 %"):
            ax.annotate(f"{s[sp][0]:.2f}×", (1, s[sp][0]), xytext=(0, 11), textcoords="offset points",
                        ha="center", fontsize=9.5, fontweight="bold", color=INK)
        batch_axis(ax, D.BATCH_E2E)
        ax.set_ylim(0.9, 1.8)
        ax.yaxis.set_major_formatter(X)
        panel_title(ax, model)
    axes[0].set_ylabel("speed-up vs dense")
    axes[1].legend(loc="upper right")
    save(fig, "1_e2e_speedup.png")


# ---------------------------------------------------------------- 2. throughput
def fig_throughput():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=0.075, right=0.95, top=0.74, bottom=0.15, wspace=0.22)
    header(fig, "More tokens per second at every batch size",
           "Generated tokens per second = batch / time per decode step. Higher is better.")
    for ax, model in zip(axes, D.E2E_MS):
        m = D.E2E_MS[model]
        series = [("dense bf16", m["dense"], DENSE, -9), ("DELTA4-E 50 %", m["50 %"], D50, 0),
                  ("DELTA4-E 60 %", m["60 %"], D60, 9)]
        for name, ms, c, dy in series:
            tps = [b / (t / 1000) for b, t in zip(D.BATCH_E2E, ms)]
            smooth(ax, D.BATCH_E2E, tps, c, name, z=4 if "60" in name else 3)
            ax.annotate(f"{tps[-1]:,.0f}", (64, tps[-1]), xytext=(9, dy), textcoords="offset points", va="center",
                        fontsize=9.3, color=INK, fontweight="bold")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(mt.NullLocator())
        lo, hi = min(b / (t / 1000) for b, t in zip(D.BATCH_E2E, m["dense"])), 64 / (min(m["60 %"]) / 1000)
        ax.set_yticks([v for v in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo / 1.6 <= v <= hi * 1.6])
        batch_axis(ax, D.BATCH_E2E)
        ax.set_xlim(1 / 1.25, 64 * 2.0)
        panel_title(ax, model)
        ax.set_ylabel("tokens / s (log scale)")
    axes[0].legend(loc="upper left")
    save(fig, "2_throughput.png")


# ---------------------------------------------------------------- 3. kernels vs baselines
def fig_kernels():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.73, bottom=0.25, wspace=0.12)
    header(fig, "Kernel speed: well ahead of dense, level with SpInfer",
           "One Qwen3-8B decoder layer (4 matrix multiplies), GPU time from Nsight Compute. "
           "Above 1.0 = DELTA4-E faster.")
    for ax, sp in zip(axes, D.LAYER_GPU):
        ax.axhspan(0.8, 1.0, color="#f6f5f1", zorder=0)
        ax.axhline(1, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
        for name, ys in D.LAYER_GPU[sp].items():
            pts = [(b, y) for b, y in zip(D.BATCH_K, ys) if y is not None]
            smooth(ax, *zip(*pts), BASE[name], name, lw=2.3, ms=6.5)
        batch_axis(ax, D.BATCH_K)
        ax.set_ylim(0.8, 2.0)
        ax.yaxis.set_major_formatter(X)
        panel_title(ax, f"Wanda {sp} sparse")
        ax.text(0.86, 0.83, "below 1.0×: baseline faster", color=MUTED, fontsize=8.5, ha="left")
    axes[0].set_ylabel("their time / our time")
    h, _ = axes[0].get_legend_handles_labels()
    fig.legend(h, ["vs cuBLAS (dense)", "vs ZipGEMM (lossless dense)", "vs SpInfer (sparse)",
                   "vs SpInfer-E (SpInfer + our value code)"], loc="lower center", ncol=4, fontsize=9.3)
    save(fig, "3_kernels_vs_baselines.png")


# ---------------------------------------------------------------- 4. per-matrix heatmap
def fig_heatmap():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    fig.subplots_adjust(left=0.075, right=0.9, top=0.72, bottom=0.14, wspace=0.18)
    header(fig, "Every weight matrix runs faster than cuBLAS",
           "Qwen3-8B, speed-up vs dense cuBLAS per matrix and batch size (L2 cache flushed before each call).")
    for ax, sp in zip(axes, D.PER_MATRIX_VS_CUBLAS):
        z = np.array(D.PER_MATRIX_VS_CUBLAS[sp])
        im = ax.imshow(z, cmap=BLUES, vmin=1.2, vmax=2.2, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                v = z[i, j]
                ax.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if v > 1.65 else INK)
        ax.set_xticks(range(5), [str(b) for b in D.BATCH_K])
        ax.set_yticks(range(4), D.MATRICES)
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color=SURF, linewidth=3)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="y", colors=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("batch size")
        panel_title(ax, f"Wanda {sp} sparse")
    cax = fig.add_axes([0.92, 0.14, 0.013, 0.58])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, length=0)
    cb.ax.yaxis.set_major_formatter(X)
    save(fig, "4_per_matrix_heatmap.png")


# ---------------------------------------------------------------- 5. bytes per weight
def fig_bytes():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.72, bottom=0.17, wspace=0.08)
    header(fig, "The smallest format among the compared sparse methods",
           "Bytes stored (and read from memory) per weight, relative to dense bf16. Lower is better.")
    names = list(D.BYTES)
    colors = [DENSE, BASE["Flash-LLM"], BASE["DELTA4"], BASE["SpInfer"], D60]
    for k, (ax, sp) in enumerate(zip(axes, ["50 %", "60 %"])):
        vals = [D.BYTES[n][k] for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, height=0.62, color=colors, zorder=2)
        for yi, v, n in zip(y, vals, names):
            ax.text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=9.8,
                    fontweight="bold" if n == "DELTA4-E" else "normal", color=INK)
        ax.set_yticks(y, names)
        ax.tick_params(axis="y", colors=INK)
        for lab in ax.get_yticklabels():
            if lab.get_text() == "DELTA4-E":
                lab.set_fontweight("bold")
        ax.set_xlim(0, 1.15)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.1f}"))
        panel_title(ax, f"{sp} sparse")
    fig.text(0.11, 0.03, "DELTA4-E, DELTA4: measured on Qwen3-8B.  SpInfer, Flash-LLM: from their storage format "
             "(bitmap + 16-bit values; 16-bit value + 16-bit index).", fontsize=8.3, color=MUTED)
    save(fig, "5_bytes_per_weight.png")


# ---------------------------------------------------------------- 6. exponent statistics
def fig_exponents():
    st = json.load(open(os.path.join(HERE, D.EXPSTATS_JSON)))
    fig, ax = plt.subplots(figsize=(11, 4.1))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.15)
    header(fig, "Why a 12-bit value code is lossless: pruning shrinks the exponent range",
           "Distinct bf16 exponents among the nonzeros of each Gemma 4 31B weight matrix (410 matrices).")
    groups = [("dense", "dense (unpruned)", DENSE), ("50", "Wanda 50 %", D50), ("60", "Wanda 60 %", D60)]
    w = 0.29
    for k, (key, lab, c) in enumerate(groups):
        cnt = Counter(m["distinct"] for m in st[key])
        xs = np.array(sorted(cnt))
        ax.bar(xs + (k - 1) * w, [cnt[x] for x in xs], width=w - 0.03, color=c, label=lab, zorder=2)
    top = ax.get_ylim()[1]
    ax.axvspan(5.5, 15.5, color="#eef5fd", zorder=0)
    ax.axvline(15.5, color=D60, lw=1.4, ls=(0, (4, 3)))
    ax.text(16, top * 0.93, "codebook holds 15 exponents:\nevery pruned matrix fits, 0 patches",
            color=D60, fontsize=9.3, va="top", fontweight="bold")
    ax.text(25.2, top * 0.45, "dense: 26–33 exponents,\nwould not fit  →", color=INK2, fontsize=9.3, va="center",
            ha="right")
    ax.set_xticks(range(6, 36, 2))
    ax.set_xlim(5.5, 34.5)
    ax.set_xlabel("distinct exponents in the matrix")
    ax.set_ylabel("number of matrices")
    ax.legend(loc="upper left", bbox_to_anchor=(0.36, 0.78))
    save(fig, "6_exponent_range.png")


# ---------------------------------------------------------------- 7. idle GPU resources
def fig_idle():
    fig, ax = plt.subplots(figsize=(11, 4.1))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.74, bottom=0.12)
    header(fig, "Decompression runs on GPU units that dense decoding leaves idle",
           f"Qwen3-8B gate+up matrix, 50 % sparse, batch 64: share of each unit in use.  "
           f"Time {D.IDLE_TIME_US[0]} µs (cuBLAS) → {D.IDLE_TIME_US[1]} µs (DELTA4-E).")
    names = [r[0] for r in D.IDLE][::-1]
    a = np.array([r[1] for r in D.IDLE][::-1])
    b = np.array([r[2] for r in D.IDLE][::-1])
    y = np.arange(len(names))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, a, height=h, color=DENSE, label="cuBLAS (dense)", zorder=2)
    ax.barh(y - h / 2 - 0.01, b, height=h, color=D60, label="DELTA4-E", zorder=2)
    for yi, va, vb in zip(y, a, b):
        ax.text(va + 1, yi + h / 2, f"{va:g} %", va="center", fontsize=9, color=INK2)
        ax.text(vb + 1, yi - h / 2, f"{vb:g} %", va="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax.legend(loc="lower right")
    save(fig, "7_idle_resources.png")


# ---------------------------------------------------------------- 8. memory + accuracy
def fig_memory():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.72, bottom=0.12, wspace=0.25)
    header(fig, "Half the memory, and no accuracy lost beyond pruning",
           "DELTA4-E stores the pruned weights exactly, so perplexity is that of the pruned model.")
    cols = [DENSE, D50, D60]
    w = 0.25
    panels = [("Weight memory (GiB)", D.MEMORY, ["dense bf16", "DELTA4-E 50 %", "DELTA4-E 60 %"], "{:.1f}"),
              ("WikiText-2 perplexity (lower is better)", D.PPL, ["dense", "Wanda 50 %", "Wanda 60 %"], "{:.2f}")]
    for ax, (title, dd, labels, fmt) in zip(axes, panels):
        models = list(dd)
        peak = max(max(r) for r in dd.values())
        for i in range(3):
            xs = np.arange(len(models)) + (i - 1) * (w + 0.03)
            vals = [dd[m][i] for m in models]
            ax.bar(xs, vals, width=w, color=cols[i], label=labels[i], zorder=2)
            for x, v in zip(xs, vals):
                ax.text(x, v + peak * 0.015, fmt.format(v), ha="center", fontsize=9, color=INK,
                        fontweight="bold" if i else "normal")
        ax.set_xticks(range(len(models)), models)
        ax.tick_params(axis="x", colors=INK, labelsize=10.5)
        ax.set_ylim(0, peak * 1.12)
        panel_title(ax, title)
        ax.legend(loc="upper left", fontsize=9)
    save(fig, "8_memory_accuracy.png")


# ---------------------------------------------------------------- 9. format: one stored nonzero
def fig_format():
    fig = plt.figure(figsize=(11, 4.4))
    header(fig, "One nonzero weight in 16 bits, decoded with one AND and one add",
           "DELTA4-E v2 word (docs/2_delta4e_tensorcore/DELTA4E.md §4.4). The exponent becomes a 4-bit index into "
           "the matrix's 15-exponent window.")
    ax = fig.add_axes([0.03, 0.02, 0.94, 0.8])
    ax.set_xlim(-3.2, 16.4)
    ax.set_ylim(0, 10)
    ax.set_axis_off()
    SIGN, EXP, MANT, POS = "#e87ba4", "#86b6ef", "#cde2fb", "#eda100"

    def row(y, fields, label, sub):
        x = 0
        for n, name, c, tc in fields:
            ax.add_patch(FancyBboxPatch((x + 0.06, y), n - 0.12, 1.5, boxstyle="round,pad=0,rounding_size=0.18",
                                        fc=c, ec="none"))
            ax.text(x + n / 2, y + 0.9, name, ha="center", va="center", fontsize=10, fontweight="bold", color=tc)
            ax.text(x + n / 2, y + 0.3, f"{n} bit" + ("s" if n > 1 else ""), ha="center", va="center", fontsize=7.8,
                    color=tc, alpha=0.8)
            x += n
        ax.text(-0.4, y + 1.0, label, ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(-0.4, y + 0.38, sub, ha="right", va="center", fontsize=8.8, color=INK2)

    row(7.0, [(1, "s", SIGN, INK), (8, "exponent", EXP, INK), (7, "mantissa", MANT, INK)],
        "bf16 weight", "dense: zeros stored too")
    row(3.0, [(1, "s", SIGN, INK), (4, "Δ position", POS, INK), (4, "exp index", D60, "white"),
              (7, "mantissa", MANT, INK)], "DELTA4-E word", "only the nonzeros")
    arrow = dict(arrowstyle="-|>", color=MUTED, lw=1.4, shrinkA=3, shrinkB=3, mutation_scale=12)
    ax.annotate("", (0.5, 4.55), (0.5, 6.95), arrowprops=arrow)
    ax.annotate("", (7.0, 4.55), (5.0, 6.95), arrowprops=arrow)
    ax.annotate("", (12.5, 4.55), (12.5, 6.95), arrowprops=arrow)
    ax.text(7.2, 5.75, "index = exponent − base\nlossless inside the 15-wide window;\nrare outliers kept as exact patches",
            fontsize=8.8, color=INK2, ha="left", va="center", linespacing=1.3)
    ax.text(3.0, 2.75, "gap to the previous nonzero\nin its 64×64 tile (1–16)", fontsize=8.8, color=INK2,
            ha="center", va="top", linespacing=1.3)
    ax.text(16.0, 1.25, "decode on the GPU:   bf16 = (w & 0x87FF) + (base << 7)", fontsize=10, color=D60,
            ha="right", va="center", family="DejaVu Sans Mono", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.6", fc="#f4f8fe", ec="#d6e5f8"))
    save(fig, "9_format.png")


if __name__ == "__main__":
    for f in os.listdir(OUT):
        if f.endswith(".png"):
            os.remove(os.path.join(OUT, f))
    for fn in (fig_banner, fig_e2e, fig_throughput, fig_kernels, fig_heatmap, fig_bytes, fig_exponents, fig_idle,
               fig_memory, fig_format):
        fn()
