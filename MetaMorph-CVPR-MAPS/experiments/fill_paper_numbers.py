#!/usr/bin/env python3
"""
Fill in [TBD] placeholders in main.tex with actual experiment results.
Run this after the experiment completes and figures are generated.
"""

import json
import re
import numpy as np
from pathlib import Path
from collections import defaultdict


def bootstrap_ci(data, n_bootstrap=10000, ci=0.95):
    data = np.array([d for d in data if d is not None and not np.isnan(d)])
    if len(data) < 3:
        return np.mean(data) if len(data) > 0 else 0, 0, 1
    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_bootstrap)]
    boot_means = np.sort(boot_means)
    alpha = 1 - ci
    return np.mean(data), boot_means[int(alpha/2*n_bootstrap)], boot_means[int((1-alpha/2)*n_bootstrap)]


def load_results():
    for f in ["experiments/results/results_v2_final.json",
              "experiments/results/results_v2_partial.json"]:
        p = Path(f)
        if p.exists():
            with open(p) as fh:
                raw = json.load(fh)
            results = [r for r in raw if r.get("invariance") is not None]
            print(f"Loaded {len(results)} valid results from {f}")
            return results
    return []


def compute_all_stats(results):
    """Compute all statistics needed for the paper."""
    stats = {}

    models = sorted(set(r["model"] for r in results))
    transforms = ["resize", "rotation", "border_text", "jpeg", "blur", "crop"]
    categories = sorted(set(r["category"] for r in results))

    # Filter to certified only
    certified = [r for r in results if r.get("certified", True)]

    # Table 3: Overall MIS per model
    stats["model_table"] = {}
    for m in models:
        vals = [r["invariance"] for r in certified if r["model"] == m]
        mean, lo, hi = bootstrap_ci(vals)
        fail = np.mean([1 if v < 0.5 else 0 for v in vals]) * 100 if vals else 0
        stats["model_table"][m] = {
            "mis": f"{mean:.3f}",
            "ci": f"[{lo:.3f}, {hi:.3f}]",
            "fail": f"{fail:.1f}\\%",
        }

    # Table 5: Transform MIS
    stats["transform_table"] = {}
    for t in transforms:
        vals = [r["invariance"] for r in certified if r["transform"] == t]
        if vals:
            mean, lo, hi = bootstrap_ci(vals)
            stats["transform_table"][t] = {
                "mis": f"{mean:.3f}",
                "ci": f"[{lo:.3f}, {hi:.3f}]",
            }

    return stats


def fill_paper(stats):
    """Replace [TBD] in main.tex with real numbers."""
    with open("main.tex") as f:
        content = f.read()

    model_labels = {
        "gpt4o": "GPT-4o",
        "gpt4o-mini": "GPT-4o Mini",
        "gemini-flash": "Gemini 2.0 Flash",
        "qwen-vl-72b": "Qwen2.5-VL-72B",
        "qwen-vl-7b": "Qwen2.5-VL-7B",
    }

    transform_labels = {
        "resize": "Resize",
        "rotation": "Rotation",
        "border_text": "Border Text",
        "jpeg": "JPEG",
        "blur": "Blur",
        "crop": "Crop",
    }

    # Fill model table
    for model, label in model_labels.items():
        if model in stats["model_table"]:
            s = stats["model_table"][model]
            # Find the row for this model and replace TBDs
            # Pattern: "Label & [TBD] & [TBD] & [TBD] \\"
            old = f"{label} & [TBD] & [TBD] & [TBD]"
            new = f"{label} & {s['mis']} & {s['ci']} & {s['fail']}"
            content = content.replace(old, new)

    # Fill transform table
    for transform, label in transform_labels.items():
        if transform in stats["transform_table"]:
            s = stats["transform_table"][transform]
            old = f"{label} & [TBD] & [TBD]"
            new = f"{label} & {s['mis']} & {s['ci']}"
            content = content.replace(old, new)

    with open("main.tex", "w") as f:
        f.write(content)

    remaining_tbd = content.count("[TBD]")
    print(f"Filled paper. Remaining [TBD]: {remaining_tbd}")


if __name__ == "__main__":
    results = load_results()
    if not results:
        print("No results found. Run experiments first.")
        exit(1)

    stats = compute_all_stats(results)

    print("\n=== Paper Statistics ===")
    print("\nModel MIS (certified):")
    for m, s in stats["model_table"].items():
        print(f"  {m}: {s['mis']} {s['ci']} fail={s['fail']}")

    print("\nTransform MIS (certified):")
    for t, s in stats["transform_table"].items():
        print(f"  {t}: {s['mis']} {s['ci']}")

    fill_paper(stats)
    print("\nmain.tex updated with real numbers.")
