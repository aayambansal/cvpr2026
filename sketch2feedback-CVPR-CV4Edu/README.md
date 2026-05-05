# Sketch2Feedback

**A Grammar-in-the-Loop Framework for Rubric-Aligned Feedback on Student STEM Diagrams**

Aayam Bansal &middot; IEEE &middot; [aayambansal@ieee.org](mailto:aayambansal@ieee.org)

> **Paper**: [Sketch2Feedback (PDF)](final-paper/sketch2feedback_arxiv.pdf) &mdash; Submitted to CV4Edu Workshop at CVPR 2026

---

## Overview

Sketch2Feedback is a modular pipeline for providing rubric-aligned formative feedback on student-drawn STEM diagrams (free-body diagrams and circuit schematics). Instead of relying on an end-to-end vision-language model that may hallucinate errors, the framework decomposes the task into four stages:

1. **Hybrid Perception** &mdash; Classical CV (CLAHE, adaptive thresholding, contour analysis, HoughLinesP) detects primitives (arrows, wires, components, junctions) with heuristic confidence scores.
2. **Symbolic Graph** &mdash; Detected primitives form a typed graph G=(V,E) with spatial proximity edges.
3. **Constraint Checking** &mdash; Domain-specific rules are checked against a scenario key. A confidence threshold filters violations from low-confidence detections.
4. **Constrained VLM Feedback** &mdash; Only verified violations are passed to Qwen2-VL-2B, which generates natural-language feedback. The VLM cannot fabricate errors the constraint checker did not detect.

<p align="center">
  <img src="final-paper/anonymous/figures/pipeline_overview_new.png" width="90%" alt="Sketch2Feedback Pipeline Overview"/>
</p>

## Key Results

Evaluated on **n=100** test samples per benchmark with 95% bootstrap CIs:

| Model | FBD F1 | FBD Hall. | Circuit F1 | Circuit Hall. |
|---|---|---|---|---|
| Grammar+VLM (2B, ours) | 0.311 | 0.460 | 0.264 | 0.970 |
| E2E LLaVA-7B | 0.396 | 0.420 | 0.047 | 0.660 |
| E2E Qwen2-VL-7B | **0.570** | 0.780 | **0.528** | 0.980 |
| YOLO+Grammar | 0.364 | 0.600 | --- | --- |
| Ensemble Oracle | 0.556 | **0.320** | 0.290 | 0.910 |

**Findings:**
- No single architecture dominates across domains.
- Qwen2-VL-7B achieves the highest raw F1 but with unacceptable hallucination rates (0.78--0.98) for classroom use.
- The ensemble oracle (F1=0.556, Hall.=0.320 on FBDs) demonstrates exploitable complementarity between grammar and end-to-end approaches.
- Confidence thresholding at tau=0.7 reduces circuit hallucination from 0.970 to 0.880 with no F1 loss.
- The grammar pipeline's hallucination traces to CV false positives (fixable), not VLM confabulation.
- LLM-as-judge confirms the grammar pipeline produces more actionable circuit feedback (4.85/5 vs 3.11/5).

## Repository Structure

```
Sketch2Feedback/
├── src/                            # Core implementation
│   ├── dataset_generator.py        #   Synthetic diagram generation (FBD + circuit)
│   ├── grammar_pipeline.py         #   4-stage grammar-in-the-loop pipeline
│   ├── baselines.py                #   E2E-LMM baselines (LLaVA, Qwen2-VL)
│   └── evaluation.py               #   Metrics, bootstrap CIs, LLM-as-judge
│
├── final-paper/                    # LaTeX paper (CVPR workshop format)
│   ├── anonymous/                  #   Double-blind submission version
│   ├── named/                      #   ArXiv version with author info
│   └── sketch2feedback_arxiv.pdf   #   Compiled paper (named)
│
├── generate_datasets.py            # Generate FBD-10 and Circuit-10 benchmarks
├── run_experiments.py              # Run full evaluation suite
├── evaluate.py                     # Standalone evaluation entry point
├── generate_figures_real.py        # Generate paper figures from results
├── requirements.txt                # Python dependencies
└── LICENSE                         # MIT License
```

## Getting Started

### Prerequisites

- Python 3.10--3.13
- NVIDIA GPU with >= 8GB VRAM (for VLM inference)
- CUDA 11.8+

### Installation

```bash
git clone https://github.com/aayambansal/Sketch2Feedback.git
cd Sketch2Feedback
pip install -r requirements.txt
```

### Generate Datasets

```bash
# Generate 50 samples per scenario (500 total per benchmark)
python generate_datasets.py

# Or specify a custom count
python src/dataset_generator.py 50
```

This creates `data/fbd_10/` and `data/circuit_10/` with annotated synthetic diagrams across standard and hard noise tiers.

### Run Experiments

```bash
# Full evaluation (requires GPU for VLM inference)
python run_experiments.py
```

Results are saved to `results/experiment_results_v2.json`.

## Benchmarks

**FBD-10**: 10 free-body diagram scenarios (inclined plane, hanging mass, pushing block, car on road, pendulum, block on table, sliding block, elevator, projectile, spring-mass). Error types: missing force, wrong direction, extra force.

**Circuit-10**: 10 circuit topologies (series, parallel, series-parallel, diode polarity, battery-resistor, LED+resistor, voltage divider, current source, capacitor charge/discharge, grounded reference). Error types: missing component, missing ground, wrong polarity.

Each benchmark contains 500 synthetic images (400 train / 100 test) with controlled noise augmentation across standard and hard tiers.

## Citation

```bibtex
@inproceedings{bansal2026sketch2feedback,
  title={Sketch2Feedback: A Grammar-in-the-Loop Framework for
         Rubric-Aligned Feedback on Student {STEM} Diagrams},
  author={Bansal, Aayam},
  booktitle={CV4Edu Workshop at CVPR},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
