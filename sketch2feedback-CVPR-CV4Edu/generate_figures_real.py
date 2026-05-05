#!/usr/bin/env python3
"""
Generate publication-quality figures for the Sketch2Feedback paper.
Reads real experiment results from results/experiment_results_gpu.json.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_PATH = Path(__file__).parent / "results" / "experiment_results_gpu.json"
FIGURES_DIR = Path(__file__).parent / "research_paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open(RESULTS_PATH) as f:
    raw = json.load(f)

# ---------------------------------------------------------------------------
# Global style — clean academic look
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,       # TrueType fonts in PDF (editable text)
    "ps.fonttype": 42,
})

# ---------------------------------------------------------------------------
# Palette — colorblind-friendly (blue / orange / green)
# ---------------------------------------------------------------------------
COLORS = {
    "Grammar+VLM": "#0072B2",   # blue
    "E2E-LMM":     "#E69F00",   # orange
    "Vision-Only":  "#009E73",   # green
}
MODEL_ORDER = ["Grammar+VLM", "E2E-LMM", "Vision-Only"]
BENCHMARKS = ["FBD-10", "Circuit-10"]

# ---------------------------------------------------------------------------
# Helper: extract metric by (benchmark, model)
# ---------------------------------------------------------------------------
def get(benchmark, model, metric_path):
    """Retrieve a metric from the results dict.  metric_path may be dotted."""
    key = f"{benchmark}_{model}"
    m = raw[key]["metrics"]
    for part in metric_path.split("."):
        m = m[part] if isinstance(m, dict) else m
    return m


def ci_err(benchmark, model, ci_key):
    """Return (lower_err, upper_err) suitable for matplotlib errorbar yerr.

    Clamps to zero to avoid negative error-bar lengths when the CI
    bounds were computed on a different statistic or via bootstrap.
    """
    key = f"{benchmark}_{model}"
    lo, hi = raw[key]["metrics"][ci_key]
    val_key = "micro_f1" if "f1" in ci_key else "hallucination_rate"
    val = raw[key]["metrics"][val_key]
    return (max(0.0, val - lo), max(0.0, hi - val))


# ===================================================================
# Figure 1 — Detection heatmap (per-type F1)
# ===================================================================
def fig_detection_heatmap():
    # Collect all unique error types across benchmarks
    fbd_types = ["wrong_direction", "missing_force", "extra_force"]
    circ_types = ["missing_ground", "missing_component", "wrong_polarity"]
    all_types = fbd_types + circ_types

    nice = {
        "wrong_direction": "Wrong direction",
        "missing_force": "Missing force",
        "extra_force": "Extra force",
        "missing_ground": "Missing ground",
        "missing_component": "Missing comp.",
        "wrong_polarity": "Wrong polarity",
    }

    # Build matrix: rows = error types, columns = (bench, model)
    col_labels = []
    for b in BENCHMARKS:
        for m in MODEL_ORDER:
            col_labels.append(f"{m}\n({b})")

    matrix = np.full((len(all_types), len(col_labels)), np.nan)
    for ci, (b, m) in enumerate([(b, m) for b in BENCHMARKS for m in MODEL_ORDER]):
        per_type = raw[f"{b}_{m}"]["metrics"]["per_type_f1"]
        for ri, etype in enumerate(all_types):
            if etype in per_type:
                matrix[ri, ci] = per_type[etype]

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    # Mask NaN for display
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#f0f0f0")

    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Ticks
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, ha="center", fontsize=6)
    ax.set_yticks(range(len(all_types)))
    ax.set_yticklabels([nice[t] for t in all_types])

    # Annotate cells
    for ri in range(len(all_types)):
        for ci in range(len(col_labels)):
            val = matrix[ri, ci]
            if np.isnan(val):
                ax.text(ci, ri, "—", ha="center", va="center", fontsize=6, color="#999999")
            else:
                color = "white" if val > 0.5 else "black"
                ax.text(ci, ri, f"{val:.2f}", ha="center", va="center", fontsize=6, color=color)

    # Horizontal divider between FBD types and Circuit types
    ax.axhline(y=2.5, color="black", linewidth=0.8)

    # Benchmark region labels
    ax.text(-0.5, 1, "FBD-10", ha="right", va="center", fontsize=7,
            fontstyle="italic", transform=ax.get_yaxis_transform())
    ax.text(-0.5, 4, "Circuit-10", ha="right", va="center", fontsize=7,
            fontstyle="italic", transform=ax.get_yaxis_transform())

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("F1 score", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    ax.set_title("Per-Error-Type Detection F1", fontweight="bold", pad=8)

    path = FIGURES_DIR / "detection_heatmap.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Figure 2 — Hallucination comparison
# ===================================================================
def fig_hallucination():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(BENCHMARKS))
    width = 0.22

    for i, model in enumerate(MODEL_ORDER):
        vals = [get(b, model, "hallucination_rate") for b in BENCHMARKS]
        errs_lo = []
        errs_hi = []
        for b in BENCHMARKS:
            lo_e, hi_e = ci_err(b, model, "ci_hallucination")
            errs_lo.append(lo_e)
            errs_hi.append(hi_e)
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, label=model, color=COLORS[model],
               edgecolor="white", linewidth=0.5,
               yerr=[errs_lo, errs_hi], capsize=2, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("Hallucination rate")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.set_title("Hallucination Rate by Model", fontweight="bold", pad=6)

    path = FIGURES_DIR / "hallucination_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Figure 3 — Feedback quality (correctness + actionability)
# ===================================================================
def fig_feedback_quality():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.4), sharey=True)

    for ax, metric, title in zip(
        axes,
        ["correctness", "actionability"],
        ["Correctness", "Actionability"],
    ):
        x = np.arange(len(BENCHMARKS))
        width = 0.22
        for i, model in enumerate(MODEL_ORDER):
            vals = [get(b, model, metric) for b in BENCHMARKS]
            offset = (i - 1) * width
            ax.bar(x + offset, vals, width, label=model, color=COLORS[model],
                   edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(BENCHMARKS, fontsize=6)
        ax.set_title(title, fontweight="bold", fontsize=8, pad=4)
        ax.set_ylim(0, 5.5)

    axes[0].set_ylabel("Likert score (1–5)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=5.5)

    fig.subplots_adjust(wspace=0.08)
    path = FIGURES_DIR / "feedback_quality_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Figure 4 — ECE
# ===================================================================
def fig_ece():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(BENCHMARKS))
    width = 0.22

    for i, model in enumerate(MODEL_ORDER):
        vals = [get(b, model, "ece") for b in BENCHMARKS]
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, label=model, color=COLORS[model],
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("Expected Calibration Error")
    ax.set_ylim(0, 0.65)
    ax.legend(frameon=False, loc="upper right", fontsize=6)
    ax.set_title("Calibration Error (ECE) by Model", fontweight="bold", pad=6)

    path = FIGURES_DIR / "ece_plots.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Figure 5 — Efficiency (latency, log scale)
# ===================================================================
def fig_efficiency():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(BENCHMARKS))
    width = 0.22

    for i, model in enumerate(MODEL_ORDER):
        vals = [get(b, model, "mean_latency_ms") for b in BENCHMARKS]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=COLORS[model],
                      edgecolor="white", linewidth=0.5)
        # Annotate values on bars
        for bar, v in zip(bars, vals):
            y = bar.get_height()
            label = f"{v:.0f}" if v > 100 else f"{v:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, y * 1.15, label,
                    ha="center", va="bottom", fontsize=5.5)

    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("Latency (ms)")
    ax.set_yscale("log")
    ax.set_ylim(1, 30000)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.set_title("Inference Latency by Model", fontweight="bold", pad=6)

    path = FIGURES_DIR / "efficiency_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Figure 6 — Detection Micro-F1 (main result)
# ===================================================================
def fig_detection_f1():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(BENCHMARKS))
    width = 0.22

    for i, model in enumerate(MODEL_ORDER):
        vals = [get(b, model, "micro_f1") for b in BENCHMARKS]
        errs_lo = []
        errs_hi = []
        for b in BENCHMARKS:
            lo_e, hi_e = ci_err(b, model, "ci_f1")
            errs_lo.append(lo_e)
            errs_hi.append(hi_e)
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, label=model, color=COLORS[model],
               edgecolor="white", linewidth=0.5,
               yerr=[errs_lo, errs_hi], capsize=2, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS)
    ax.set_ylabel("Micro-F1")
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, loc="upper right", fontsize=6)
    ax.set_title("Error Detection Micro-F1", fontweight="bold", pad=6)

    path = FIGURES_DIR / "detection_f1_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print(f"Loading results from {RESULTS_PATH}")
    print(f"Saving figures to {FIGURES_DIR}/\n")

    fig_detection_heatmap()
    fig_hallucination()
    fig_feedback_quality()
    fig_ece()
    fig_efficiency()
    fig_detection_f1()

    print("\nAll 6 figures generated successfully.")
