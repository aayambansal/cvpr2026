#!/usr/bin/env python3
"""
MetaMorph v2: Generate all publication-quality figures.
Addresses reviewer concerns:
  - Bootstrap confidence intervals on all plots
  - Certified vs uncertified split
  - Separate invariance vs correctness
  - More statistical rigor
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from pathlib import Path

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Colorblind-safe palette (expanded for 5 models)
COLORS = {
    'gpt4o': '#0072B2',
    'gpt4o-mini': '#E69F00',
    'gemini-flash': '#009E73',
    'qwen-vl-72b': '#CC79A7',
    'qwen-vl-7b': '#D55E00',
}
MODEL_LABELS = {
    'gpt4o': 'GPT-4o',
    'gpt4o-mini': 'GPT-4o Mini',
    'gemini-flash': 'Gemini 2.0 Flash',
    'qwen-vl-72b': 'Qwen2.5-VL-72B',
    'qwen-vl-7b': 'Qwen2.5-VL-7B',
}
TRANSFORM_LABELS = {
    'resize': 'Resize',
    'crop': 'Crop',
    'rotation': 'Rotation',
    'jpeg': 'JPEG',
    'blur': 'Blur',
    'border_text': 'Border Text',
}
TRANSFORM_ORDER = ['resize', 'crop', 'rotation', 'jpeg', 'blur', 'border_text']
CATEGORY_LABELS = {
    'counting': 'Counting',
    'color_recognition': 'Color Recog.',
    'text_reading': 'Text/OCR',
    'chart_reading': 'Chart Reading',
    'scene_understanding': 'Scene Underst.',
    'spatial': 'Spatial',
    'natural_recognition': 'Natural Recog.',
    'natural_scene': 'Natural Scene',
}

FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)


def bootstrap_ci(data, n_bootstrap=5000, ci=0.95):
    """Compute bootstrap confidence interval."""
    data = np.array([d for d in data if d is not None and not np.isnan(d)])
    if len(data) < 3:
        return np.mean(data) if len(data) > 0 else 0, 0, 1
    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_bootstrap)]
    boot_means = np.sort(boot_means)
    alpha = 1 - ci
    return np.mean(data), boot_means[int(alpha/2 * n_bootstrap)], boot_means[int((1-alpha/2) * n_bootstrap)]


# ── Load Data ──────────────────────────────────────────────────────────────
def load_results(filepath="experiments/results/results_v2_final.json"):
    """Load results, falling back to partial if final doesn't exist."""
    for f in [filepath, "experiments/results/results_v2_partial.json",
              "experiments/results/results_partial.json"]:
        p = Path(f)
        if p.exists():
            print(f"Loading from {f}")
            with open(p) as fh:
                raw = json.load(fh)
            # Normalize old format to new
            results = []
            for r in raw:
                if r.get("invariance") is None and r.get("consistency") is not None:
                    r["invariance"] = r["consistency"]
                if r.get("invariance") is not None and r.get("model") not in ('claude-sonnet', 'claude-haiku'):
                    results.append(r)
            print(f"Loaded {len(results)} valid results")
            return results
    print("ERROR: No results file found")
    return []

results = load_results()
if not results:
    print("No results to plot. Run experiments first.")
    exit(1)

models_in_data = sorted(set(r['model'] for r in results))
print(f"Models: {models_in_data}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1: Robustness Degradation Curves (per transform, all models)
# ═══════════════════════════════════════════════════════════════════════════
print("\nGenerating Figure 1: Robustness curves with CIs...")

transforms_in_data = [t for t in TRANSFORM_ORDER if any(r['transform'] == t for r in results)]
n_plots = len(transforms_in_data)
ncols = min(3, n_plots)
nrows = (n_plots + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(7, 2.2 * nrows), sharey=True)
if nrows == 1:
    axes = axes.reshape(1, -1)
axes_flat = axes.flatten()

for idx, tname in enumerate(transforms_in_data):
    ax = axes_flat[idx]
    for model in models_in_data:
        subset = [r for r in results if r['model'] == model and r['transform'] == tname]
        if not subset:
            continue
        sev_data = defaultdict(list)
        for r in subset:
            sev_data[r['severity']].append(r['invariance'])

        sevs = sorted(sev_data.keys())
        means, ci_lows, ci_highs = [], [], []
        for s in sevs:
            m, lo, hi = bootstrap_ci(sev_data[s])
            means.append(m)
            ci_lows.append(m - lo)
            ci_highs.append(hi - m)

        color = COLORS.get(model, '#666666')
        ax.errorbar(sevs, means, yerr=[ci_lows, ci_highs], marker='o', markersize=3,
                    color=color, label=MODEL_LABELS.get(model, model),
                    linewidth=1.2, capsize=2, capthick=0.8)

    ax.set_title(TRANSFORM_LABELS.get(tname, tname), fontweight='bold')
    ax.set_xlabel('Severity')
    ax.set_ylim(0.2, 1.05)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    if idx % ncols == 0:
        ax.set_ylabel('Invariance Score')

# Hide unused axes
for idx in range(len(transforms_in_data), len(axes_flat)):
    axes_flat[idx].set_visible(False)

handles, labels = axes_flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=min(5, len(models_in_data)),
           bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=7)
plt.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(FIGDIR / "fig1_robustness_curves.pdf")
fig.savefig(FIGDIR / "fig1_robustness_curves.png")
print("  Saved fig1_robustness_curves")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2: Heatmap - Model x Transformation
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 2: Model-Transform heatmap...")

matrix = np.zeros((len(models_in_data), len(transforms_in_data)))
for i, m in enumerate(models_in_data):
    for j, t in enumerate(transforms_in_data):
        vals = [r['invariance'] for r in results if r['model'] == m and r['transform'] == t]
        matrix[i, j] = np.mean(vals) if vals else np.nan

fig, ax = plt.subplots(figsize=(5, 0.5 + 0.5 * len(models_in_data)))
im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0.4, vmax=1.0)
ax.set_xticks(range(len(transforms_in_data)))
ax.set_xticklabels([TRANSFORM_LABELS.get(t, t) for t in transforms_in_data], rotation=30, ha='right')
ax.set_yticks(range(len(models_in_data)))
ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models_in_data])

for i in range(len(models_in_data)):
    for j in range(len(transforms_in_data)):
        val = matrix[i, j]
        if not np.isnan(val):
            color = 'white' if val < 0.65 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7, color=color)

fig.colorbar(im, ax=ax, shrink=0.8, label='Mean Invariance')
ax.set_title('Invariance by Model and Transformation', fontweight='bold', fontsize=9)
plt.tight_layout()
fig.savefig(FIGDIR / "fig2_heatmap.pdf")
fig.savefig(FIGDIR / "fig2_heatmap.png")
print("  Saved fig2_heatmap")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3: Category breakdown with CIs
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 3: Task category breakdown...")

categories = sorted(set(r['category'] for r in results))
fig, ax = plt.subplots(figsize=(7, 3.5))
x = np.arange(len(categories))
n_models = len(models_in_data)
width = 0.8 / n_models

for i, model in enumerate(models_in_data):
    vals, errs_lo, errs_hi = [], [], []
    for c in categories:
        data = [r['invariance'] for r in results if r['model'] == model and r['category'] == c]
        m, lo, hi = bootstrap_ci(data)
        vals.append(m)
        errs_lo.append(m - lo)
        errs_hi.append(hi - m)

    color = COLORS.get(model, '#666666')
    ax.bar(x + i*width, vals, width, yerr=[errs_lo, errs_hi],
           label=MODEL_LABELS.get(model, model), color=color,
           edgecolor='white', linewidth=0.5, capsize=2)

ax.set_ylabel('Mean Invariance Score')
ax.set_xlabel('Task Category')
ax.set_xticks(x + width * (n_models - 1) / 2)
ax.set_xticklabels([CATEGORY_LABELS.get(c, c) for c in categories], rotation=25, ha='right')
ax.set_ylim(0.3, 1.08)
ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
ax.legend(frameon=False, fontsize=6, ncol=2)
ax.set_title('Invariance by Task Category (95% Bootstrap CI)', fontweight='bold', fontsize=9)
plt.tight_layout()
fig.savefig(FIGDIR / "fig3_category_breakdown.pdf")
fig.savefig(FIGDIR / "fig3_category_breakdown.png")
print("  Saved fig3_category_breakdown")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4: Overall model comparison boxplot
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 4: Overall model comparison...")

fig, ax = plt.subplots(figsize=(1.5 + len(models_in_data), 3))
model_data = []
for m in models_in_data:
    vals = [r['invariance'] for r in results if r['model'] == m]
    model_data.append(vals)

bp = ax.boxplot(model_data, labels=[MODEL_LABELS.get(m, m) for m in models_in_data],
                patch_artist=True, widths=0.5,
                medianprops=dict(color='black', linewidth=1.5),
                whiskerprops=dict(linewidth=1), capprops=dict(linewidth=1))

for patch, model in zip(bp['boxes'], models_in_data):
    patch.set_facecolor(COLORS.get(model, '#cccccc'))
    patch.set_alpha(0.7)

# Mean markers with CI
for i, (vals, model) in enumerate(zip(model_data, models_in_data)):
    m, lo, hi = bootstrap_ci(vals)
    ax.plot(i + 1, m, 'D', color='red', markersize=4, zorder=5)
    ax.annotate(f'{m:.3f}\n[{lo:.3f},{hi:.3f}]', (i + 1, m),
                textcoords="offset points", xytext=(15, -5), fontsize=5.5, color='red')

ax.set_ylabel('Invariance Score')
ax.set_title('Overall Robustness (MRS) by Model', fontweight='bold', fontsize=9)
ax.set_ylim(-0.05, 1.15)
ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
fig.savefig(FIGDIR / "fig4_model_comparison.pdf")
fig.savefig(FIGDIR / "fig4_model_comparison.png")
print("  Saved fig4_model_comparison")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5: Failure rate by severity
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 5: Failure rate by severity...")

fig, ax = plt.subplots(figsize=(4.5, 3))
for model in models_in_data:
    subset = [r for r in results if r['model'] == model]
    sev_data = defaultdict(list)
    for r in subset:
        sev_data[r['severity']].append(1.0 if r['invariance'] < 0.5 else 0.0)

    sevs = sorted(sev_data.keys())
    rates, ci_lo, ci_hi = [], [], []
    for s in sevs:
        m, lo, hi = bootstrap_ci(sev_data[s])
        rates.append(m * 100)
        ci_lo.append((m - lo) * 100)
        ci_hi.append((hi - m) * 100)

    color = COLORS.get(model, '#666666')
    ax.errorbar(sevs, rates, yerr=[ci_lo, ci_hi], marker='s', markersize=4,
                color=color, label=MODEL_LABELS.get(model, model),
                linewidth=1.2, capsize=2)

ax.set_xlabel('Perturbation Severity Level')
ax.set_ylabel('Violation Rate (%)')
ax.set_title('Metamorphic Violation Rate vs. Severity', fontweight='bold', fontsize=9)
ax.set_xticks([1, 2, 3, 4, 5])
ax.legend(frameon=False, fontsize=6)
ax.set_ylim(-2, 70)
plt.tight_layout()
fig.savefig(FIGDIR / "fig5_failure_rate.pdf")
fig.savefig(FIGDIR / "fig5_failure_rate.png")
print("  Saved fig5_failure_rate")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 6: Certified vs Uncertified comparison (NEW - addresses reviewer)
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 6: Certified vs Uncertified invariance...")

certified = [r['invariance'] for r in results if r.get('certified', True)]
uncertified = [r['invariance'] for r in results if not r.get('certified', True)]

if certified and uncertified:
    fig, ax = plt.subplots(figsize=(4, 3))
    bp = ax.boxplot([certified, uncertified],
                    labels=['Certified\nContent-Preserving', 'Uncertified\n(Info. May Be Lost)'],
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color='black', linewidth=1.5))

    bp['boxes'][0].set_facecolor('#009E73')
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor('#D55E00')
    bp['boxes'][1].set_alpha(0.6)

    for i, data in enumerate([certified, uncertified]):
        m, lo, hi = bootstrap_ci(data)
        ax.plot(i + 1, m, 'D', color='black', markersize=5, zorder=5)
        ax.annotate(f'Mean: {m:.3f}\n[{lo:.3f}, {hi:.3f}]\nn={len(data)}',
                    (i + 1, m), textcoords="offset points", xytext=(25, -10), fontsize=6)

    ax.set_ylabel('Invariance Score')
    ax.set_title('Certified vs. Uncertified Invariance', fontweight='bold', fontsize=9)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    fig.savefig(FIGDIR / "fig6_certified_comparison.pdf")
    fig.savefig(FIGDIR / "fig6_certified_comparison.png")
    print("  Saved fig6_certified_comparison")
else:
    print("  Skipped fig6 (no certified/uncertified split in data)")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 7: Transformation examples strip
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 7: Transformation examples strip...")
from PIL import Image, ImageFilter
import io

doc_path = Path("experiments/images/document_v0.png")
if not doc_path.exists():
    doc_path = Path("experiments/images/document.png")

if doc_path.exists():
    img = Image.open(doc_path).convert("RGB")

    def jpeg_compress(img, q):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).copy()

    examples = [
        ("Original", img),
        ("Resize (50%)", img.resize((int(img.width*0.5), int(img.height*0.5)), Image.LANCZOS).resize(img.size, Image.LANCZOS)),
        ("Crop (15%)", (lambda: (lambda w,h,m: img.crop((m,m,w-m,h-m)).resize(img.size, Image.LANCZOS))(img.width, img.height, int(min(img.size)*0.15)))()),
        ("Rotate (5\u00b0)", img.rotate(5.0, resample=Image.BICUBIC, expand=False, fillcolor=(255,255,255))),
        ("JPEG (Q=10)", jpeg_compress(img, 10)),
        ("Blur (\u03c3=3.5)", img.filter(ImageFilter.GaussianBlur(radius=3.5))),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(7, 1.5))
    for ax, (title, im) in zip(axes, examples):
        ax.imshow(np.array(im))
        ax.set_title(title, fontsize=6, fontweight='bold')
        ax.axis('off')
    plt.tight_layout(pad=0.5)
    fig.savefig(FIGDIR / "fig7_transform_examples.pdf")
    fig.savefig(FIGDIR / "fig7_transform_examples.png")
    print("  Saved fig7_transform_examples")
else:
    print("  Skipped fig7 (no document image found)")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 8: Correctness-conditioned invariance (NEW)
# ═══════════════════════════════════════════════════════════════════════════
print("Generating Figure 8: Correctness-conditioned invariance...")

has_correctness = [r for r in results if r.get('orig_correctness') is not None]
if has_correctness:
    correct_inv = [r['invariance'] for r in has_correctness if r['orig_correctness'] == 1.0]
    wrong_inv = [r['invariance'] for r in has_correctness if r['orig_correctness'] == 0.0]

    if correct_inv and wrong_inv:
        fig, ax = plt.subplots(figsize=(4, 3))
        bp = ax.boxplot([correct_inv, wrong_inv],
                        labels=['Original\nCorrect', 'Original\nIncorrect'],
                        patch_artist=True, widths=0.5,
                        medianprops=dict(color='black', linewidth=1.5))
        bp['boxes'][0].set_facecolor('#0072B2')
        bp['boxes'][0].set_alpha(0.6)
        bp['boxes'][1].set_facecolor('#E69F00')
        bp['boxes'][1].set_alpha(0.6)

        for i, data in enumerate([correct_inv, wrong_inv]):
            m, lo, hi = bootstrap_ci(data)
            ax.plot(i + 1, m, 'D', color='red', markersize=4, zorder=5)
            ax.annotate(f'{m:.3f} [{lo:.3f},{hi:.3f}]', (i + 1, m),
                        textcoords="offset points", xytext=(20, 0), fontsize=6, color='red')

        ax.set_ylabel('Invariance Score')
        ax.set_title('Invariance Conditioned on Original Correctness', fontweight='bold', fontsize=9)
        plt.tight_layout()
        fig.savefig(FIGDIR / "fig8_correctness_conditioned.pdf")
        fig.savefig(FIGDIR / "fig8_correctness_conditioned.png")
        print("  Saved fig8_correctness_conditioned")
    else:
        print("  Skipped fig8 (insufficient correctness data)")
else:
    print("  Skipped fig8 (no correctness data)")

# ═══════════════════════════════════════════════════════════════════════════
# Print summary
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SUMMARY STATISTICS FOR PAPER")
print("="*60)

print(f"\nTotal valid data points: {len(results)}")

for model in models_in_data:
    vals = [r['invariance'] for r in results if r['model'] == model]
    m, lo, hi = bootstrap_ci(vals)
    fail = np.mean([1 if v < 0.5 else 0 for v in vals])
    print(f"\n{MODEL_LABELS.get(model, model)}:")
    print(f"  MRS: {m:.3f} [{lo:.3f}, {hi:.3f}] (n={len(vals)})")
    print(f"  Failure rate: {fail*100:.1f}%")

print("\nBy transformation:")
for t in TRANSFORM_ORDER:
    vals = [r['invariance'] for r in results if r['transform'] == t]
    if vals:
        m, lo, hi = bootstrap_ci(vals)
        print(f"  {TRANSFORM_LABELS.get(t,t)}: {m:.3f} [{lo:.3f}, {hi:.3f}] (n={len(vals)})")

print("\nBy category:")
for c in sorted(set(r['category'] for r in results)):
    vals = [r['invariance'] for r in results if r['category'] == c]
    m, lo, hi = bootstrap_ci(vals)
    print(f"  {CATEGORY_LABELS.get(c,c)}: {m:.3f} [{lo:.3f}, {hi:.3f}] (n={len(vals)})")

print("\nAll figures saved to figures/")
