# CVPR 2026 — Accepted Papers

This repository contains the open-source code, papers, figures, and experimental artifacts for **7 papers accepted at CVPR 2026 Workshops**.

**Author:** Aayam Bansal · [aayambansal@gmail.com](mailto:aayambansal@gmail.com)

---

## Accepted Papers

| # | Title | Workshop | Folder |
|---|---|---|---|
| 1 | Do Vision-Language Models Revise Beliefs or Just Rationalize? Evidence Update Prompting for Non-Monotonic Visual Reasoning | CogVL (Submission #9) | [`BeliefRevision-CVPR-COGVL`](./BeliefRevision-CVPR-COGVL) |
| 2 | CounterBench: A Controllable Counterfactual Testbed Reveals Systematic Reasoning Failures in Vision-Language Models | CogVL (Submission #10) | [`CounterBench-CVPR-COGVL`](./CounterBench-CVPR-COGVL) |
| 3 | Think Slow, See Better? Dual-Process Prompting for Vision-Language Model Calibration | CogVL (Submission #11) | [`DualVis-CVPR-COGVL`](./DualVis-CVPR-COGVL) |
| 4 | DualProc: Dual-Process Prompting Reduces Confident Errors in Vision-Language Models for Grounded Retrieval and Agentic Pipelines | GRAIL-V (Submission #23) | [`DualProc-CVPR-GRAILV`](./DualProc-CVPR-GRAILV) |
| 5 | MemoryMesh: Shared Episodic Spatial Memory for Ground-Air Cooperative Search | Precognition (Submission #6) | [`MemoryMesh-CVPR-PreCog`](./MemoryMesh-CVPR-PreCog) |
| 6 | MetaMorph: Content-Certified Metamorphic Testing Reveals Fragile Consistency in Vision-Language Models | MAPS (Submission #1) | [`MetaMorph-CVPR-MAPS`](./MetaMorph-CVPR-MAPS) |
| 7 | Sketch2Feedback: A Grammar-in-the-Loop Framework for Rubric-Aligned Feedback on Student STEM Diagrams | CV4Edu (Submission #9) | [`sketch2feedback-CVPR-CV4Edu`](./sketch2feedback-CVPR-CV4Edu) |

---

## 1. Belief Revision — *CogVL Workshop, Submission #9*

**Do Vision-Language Models Revise Beliefs or Just Rationalize? Evidence Update Prompting for Non-Monotonic Visual Reasoning**

When new visual evidence contradicts an initial interpretation, do vision-language models (VLMs) genuinely revise their beliefs, or do they merely rationalize their first guess? We introduce *Evidence Update Prompting*, a two-phase evaluation protocol inspired by defeasible and non-monotonic reasoning from cognitive science. We compare three prompting strategies — *Baseline*, *Belief-State* (explicit hypothesis tracking with confidence), and *Counterfactual Update* — across three frontier VLMs (GPT-4o, Gemini 2.0 Flash, Claude 3.5 Sonnet) on 52 BlackSwan-style scenarios.

**Key findings:** All models exhibit substantial *stubbornness* (37–62% of initially incorrect answers are never revised); Belief-State prompting reduces stubbornness by 13–18 pp and increases accuracy by 4–8 pp; models display striking confidence inflation in Phase B regardless of whether the answer changed. Current VLMs lack genuine belief revision mechanisms and instead engage in post-hoc rationalization.

📄 [`BeliefRevision_CameraReady.pdf`](./BeliefRevision-CVPR-COGVL/BeliefRevision_CameraReady.pdf)

---

## 2. CounterBench — *CogVL Workshop, Submission #10*

**A Controllable Counterfactual Testbed Reveals Systematic Reasoning Failures in Vision-Language Models**

We introduce CounterBench, a fully synthetic, controllable benchmark for evaluating *counterfactual consistency* in VLMs. For each of 550 test items, we programmatically generate a paired scene — an original and an *intervened* variant where exactly one semantic property is changed (object position, color, count, containment, or causal link). We measure the *Counterfactual Consistency Score* (CCS): whether the model's answer changes if and only if the intervention is relevant.

**Key findings:** Across four state-of-the-art VLMs (GPT-4o, Gemini 2.0 Flash, Qwen2.5-VL-72B, GPT-4o mini), single-image accuracy is 85–91% but CCS drops to 80–90%. *All* models score ≤66% on causal arrow-following tasks; GPT-4o mini achieves only 48% CCS on counting. Spatial and containment reasoning are near-perfect (97–100%), revealing that failures are *selective*, not uniform. The full 1,100-image benchmark generates in <1 minute with PIL.

📄 [`CounterBench_CameraReady.pdf`](./CounterBench-CVPR-COGVL/CounterBench_CameraReady.pdf)

---

## 3. DualVis — *CogVL Workshop, Submission #11*

**Think Slow, See Better? Dual-Process Prompting for Vision-Language Model Calibration**

Inspired by Kahneman's dual-process theory, we propose DualVis, a three-stage prompting protocol that elicits (1) a rapid initial answer with confidence, (2) a structured deliberation checklist enumerating alternative hypotheses, and (3) a final integrated answer with updated confidence. Evaluated on 200 image-based questions from ScienceQA using GPT-4o and Gemini 2.0 Flash.

**Key findings:** A *deliberation asymmetry* emerges — GPT-4o benefits from dual-process prompting (+0.5% accuracy, ECE improves 0.127 → 0.105), while Gemini 2.0 Flash exhibits an *overthinking effect* (−3.5% accuracy, 4:11 adverse flip ratio). Deliberation benefit concentrates on items where System 1 confidence is below 90%; high-confidence items are more susceptible to overthinking. This mirrors cognitive psychology findings that System 2 engagement does not uniformly improve judgments.

📄 [`DualVis_CameraReady.pdf`](./DualVis-CVPR-COGVL/DualVis_CameraReady.pdf)

---

## 4. DualProc — *GRAIL-V Workshop, Submission #23*

**Dual-Process Prompting Reduces Confident Errors in Vision-Language Models for Grounded Retrieval and Agentic Pipelines**

DualProc is a three-stage inference protocol inspired by Kahneman's dual-process theory: a fast System 1 guess with confidence, a forced deliberation checklist that generates and verifies alternative hypotheses, and a revised System 2 answer with updated confidence.

**Key findings:** Across 500 visual reasoning items and five VLMs (GPT-4o-mini, Gemini-2.0-Flash, Claude-3.5-Sonnet, LLaVA-1.6-34B, InternVL2-26B), DualProc reduces the confident error rate by **83–100%** while maintaining or improving accuracy. In a retrieval-augmented pipeline it improves evidence precision by 8% while reducing confident errors by 86–93%; in a 5-step agentic loop it reduces tool misuse by 75–95% and increases task completion by 3–20 pp. *Adaptive DualProc* triggers deliberation only above a confidence threshold, achieving 98% of the calibration benefit at 97% of the token cost. Statistical significance confirmed via 10-seed runs and paired t-tests (p < 0.001).

📄 [`main.pdf`](./DualProc-CVPR-GRAILV/main.pdf)

---

## 5. MemoryMesh — *Precognition Workshop, Submission #6*

**Shared Episodic Spatial Memory for Ground-Air Cooperative Search**

MemoryMesh is a shared spatial memory for ground-air cooperative search that combines delta-encoded map sharing with a goal-broadcast coordination protocol. Each agent maintains a local spatial memory map and broadcasts compact updates encoding newly observed cells together with its current navigation goal. Coordination emerges from goal exclusion zones, persistent goal pursuit, and role-aware scoring (aerial agents biased toward open areas, ground agents toward wall-dense regions).

**Key findings:** On 150×150 maps with 40 targets, MemoryMesh achieves the highest coverage (0.698) among all methods while using only 208 KB of communication — a **294× reduction** vs. full-map sharing. Goal broadcasting with exclusion (DeltaMapShareGoals) finds all 20 targets on 80×80 maps with only 100 KB bandwidth and near-zero overlap. Robustness experiments confirm graceful degradation under sensor noise (≤20%), UAV partial occlusion (≤70%), and packet loss (≤40%).

📄 [`MemoryMesh_CameraReady.pdf`](./MemoryMesh-CVPR-PreCog/MemoryMesh_CameraReady.pdf)

---

## 6. MetaMorph — *MAPS Workshop, Submission #1*

**Content-Certified Metamorphic Testing Reveals Fragile Consistency in Vision-Language Models**

MetaMorph is a metamorphic testing framework that evaluates VLM output invariance under six transformation families — resize, crop, rotation, JPEG compression, Gaussian blur, and border text — at five severity levels. We introduce *content-preserving certification*: each test pair is programmatically verified to confirm the transformation does not remove task-relevant information, separating genuine robustness failures from expected information-loss effects. We further disentangle *metamorphic invariance* (oracle-free answer agreement) from *correctness* (accuracy against ground truth).

**Key findings:** Across five VLMs (GPT-4o, GPT-4o Mini, Gemini 2.0 Flash, Qwen2.5-VL-72B, Qwen2.5-VL-7B), 53 probes, and 7,950 test pairs (6,770 certified content-preserving): (1) counting tasks remain the most fragile (certified invariance 0.805 vs. 0.98 for spatial reasoning), with failure rates up to 15.5%; (2) even on certified-preserving transforms, blur and border text cause notable degradation; (3) open-weight models match or exceed commercial systems in consistency, suggesting fragility is systemic. All results carry bootstrap 95% CIs.

📄 [`MetaMorph_CameraReady.pdf`](./MetaMorph-CVPR-MAPS/MetaMorph_CameraReady.pdf)

---

## 7. Sketch2Feedback — *CV4Edu Workshop, Submission #9*

**A Grammar-in-the-Loop Framework for Rubric-Aligned Feedback on Student STEM Diagrams**

Sketch2Feedback is a modular pipeline for rubric-aligned formative feedback on student-drawn STEM diagrams (free-body diagrams and circuit schematics). Instead of relying on an end-to-end VLM, the framework decomposes the task into four stages: hybrid perception (CLAHE, adaptive thresholding, HoughLinesP), symbolic graph construction, constraint checking against a scenario key, and constrained VLM feedback (Qwen2-VL-2B) that cannot fabricate errors the constraint checker did not detect.

**Key findings:** Evaluated on n=100 test samples per benchmark with 95% bootstrap CIs across Grammar+VLM, E2E LLaVA-7B, E2E Qwen2-VL-7B, and ensemble baselines. No single architecture dominates across domains; Qwen2-VL-7B achieves the highest raw F1 but with unacceptable hallucination rates (0.78–0.98) for classroom use. Confidence thresholding at τ=0.7 reduces circuit hallucination from 0.970 to 0.880 with no F1 loss. LLM-as-judge confirms the grammar pipeline produces more actionable circuit feedback (4.85/5 vs. 3.11/5).

📄 [`final-paper/sketch2feedback_arxiv.pdf`](./sketch2feedback-CVPR-CV4Edu/final-paper)

---

## Repository Structure

```
cvpr2026/
├── BeliefRevision-CVPR-COGVL/      # Paper 1: Belief revision in VLMs
├── CounterBench-CVPR-COGVL/        # Paper 2: Counterfactual consistency benchmark
├── DualVis-CVPR-COGVL/             # Paper 3: Dual-process prompting for calibration
├── DualProc-CVPR-GRAILV/           # Paper 4: DualProc for retrieval & agentic pipelines
├── MemoryMesh-CVPR-PreCog/         # Paper 5: Ground-air cooperative search
├── MetaMorph-CVPR-MAPS/            # Paper 6: Metamorphic testing of VLMs
└── sketch2feedback-CVPR-CV4Edu/    # Paper 7: Grammar-in-the-loop STEM feedback
```

Each folder contains the camera-ready PDF, LaTeX sources, figures, and (where applicable) experiment code, datasets, and result artifacts.

---

## Citation

If you use any of this work, please cite the relevant paper. BibTeX entries are available in each folder's `main.bib` / `references.bib`.

## Contact

**Aayam Bansal** — [aayambansal@gmail.com](mailto:aayambansal@gmail.com)

For questions about a specific paper, please open an issue and reference the folder name.
