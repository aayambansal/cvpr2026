# Literature Review: Dual-Process / System 1 & System 2 Prompting for LLMs and VLMs

**Total verified citations: 28 papers**  
**Verification method: arXiv API + CrossRef API + manual web confirmation**

---

## Summary

The intersection of Kahneman's dual-process theory with large language models and vision-language models has emerged as a rich research area spanning prompting strategies, calibration, and deliberate reasoning. A growing body of work demonstrates that LLMs and VLMs, by default, operate in a "System 1" mode—producing fast, pattern-matched responses—and that structured prompting techniques (chain-of-thought, metacognitive prompting, tree-of-thoughts) can elicit more deliberate "System 2" reasoning with significant performance gains. The field of VLM calibration reveals persistent overconfidence: models like GPT-4V and LLaVA exhibit high Expected Calibration Error, particularly on visual reasoning tasks, with verbalized confidence scores poorly aligned to actual accuracy. This creates a dangerous failure mode where VLMs are confidently wrong—a pattern well-documented by HallusionBench and related benchmarks.

Recent work in 2024-2025 has explicitly connected dual-process theory to AI systems, proposing architectures that toggle between fast (System 1) and slow (System 2) processing. Self-reflection and iterative refinement emerge as practical implementations of System 2 thinking in neural systems. However, significant gaps remain: few papers address dual-process calibration specifically for VLMs, the relationship between reasoning depth and confidence calibration is underexplored, and there is no unified framework that connects deliberate reasoning with improved confidence estimation.

---

## Category 1: Metacognitive Prompting, Self-Reflection, and Deliberation in LLMs/VLMs

### 1. Wang & Zhao (2024). "Metacognitive Prompting Improves Understanding in Large Language Models." NAACL 2024.
- **arXiv:** 2308.05342 ✅ VERIFIED
- **Summary:** Introduces metacognitive prompting (MP), where LLMs perform structured self-evaluations inspired by human introspection. MP outperforms chain-of-thought prompting on GLUE/SuperGLUE across GPT-4 and Llama2.
- **Key result:** Systematic self-evaluation improves NLU benchmarks beyond CoT.

### 2. Shinn et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning." NeurIPS 2023.
- **arXiv:** 2303.11366 ✅ VERIFIED
- **Summary:** Proposes Reflexion, a framework where language agents use verbal self-reflection from past experiences to improve performance without weight updates. A key implementation of deliberative/System 2 reasoning.
- **Key result:** Achieves state-of-the-art on AlfWorld (134 tasks), HotPotQA, and HumanEval via self-reflection loops.

### 3. Renze & Guven (2024). "Self-Reflection in LLM Agents: Effects on Problem-Solving Performance."
- **arXiv:** 2405.06682 ✅ VERIFIED
- **Summary:** Systematically tests 8 self-reflection variants in LLM agents, finding significant improvements (p < 0.001) via mistake analysis and guidance generation.
- **Key result:** Demonstrates that self-reflection-based prompting significantly boosts problem-solving across diverse tasks.

---

## Category 2: VLM Calibration (Confidence Calibration of VLMs)

### 4. Tu et al. (2024). "An Empirical Study Into What Matters for Calibrating Vision-Language Models." ICML 2024.
- **arXiv:** 2402.07417 ✅ VERIFIED
- **Summary:** Comprehensive analysis of VLM calibration across architectures, datasets, and strategies. Demonstrates that temperature scaling improves uncertainty estimation even under distribution shifts.
- **Key result:** Few-shot temperature scaling is effective for VLM calibration; different VLM architectures show distinct calibration characteristics.

### 5. Kostumov et al. (2024). "Uncertainty-Aware Evaluation for Vision-Language Models."
- **arXiv:** 2402.14418 ✅ VERIFIED
- **Summary:** Benchmarks 20+ VLMs including GPT-4, LLaVA, and CogVLM on VQA tasks across 5 datasets using conformal prediction and ECE. Finds uncertainty is not aligned with accuracy.
- **Key result:** Larger LLM backbones reduce uncertainty but don't necessarily improve calibration; conformal prediction offers coverage guarantees.

### 6. Xuan et al. (2025). "Seeing is Believing, but How Much? A Comprehensive Analysis of Verbalized Calibration in Vision-Language Models."
- **arXiv:** 2505.20236 ✅ VERIFIED
- **Summary:** Evaluates verbalized confidence in VLMs across tasks and scenarios. Proposes Visual Confidence-Aware Prompting to align confidence with actual accuracy in multimodal settings.
- **Key result:** VLMs show systematic miscalibration in verbalized confidence; visual reasoning models show slightly better alignment.

---

## Category 3: Chain-of-Thought vs. Multi-Stage Reasoning Prompting

### 7. Wei et al. (2022). "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models." NeurIPS 2022.
- **arXiv:** 2201.11903 ✅ VERIFIED
- **Summary:** The seminal CoT paper showing that generating intermediate reasoning steps dramatically improves LLM performance on arithmetic, commonsense, and symbolic reasoning tasks. Emergent in models >100B parameters.
- **Key result:** CoT improves GSM8K accuracy from ~18% to ~57% on PaLM 540B.

### 8. Yao et al. (2023). "Tree of Thoughts: Deliberate Problem Solving with Large Language Models." NeurIPS 2023.
- **arXiv:** 2305.10601 ✅ VERIFIED
- **Summary:** Generalizes CoT into a tree structure allowing multi-path exploration, self-evaluation, and backtracking. Explicitly framed as "deliberate" (System 2) problem solving.
- **Key result:** 74% success on Game of 24 vs. 4% for standard CoT prompting.

### 9. Kojima et al. (2022). "Large Language Models are Zero-Shot Reasoners." NeurIPS 2022.
- **arXiv:** 2205.11916 ✅ VERIFIED
- **Summary:** Shows that simply adding "Let's think step by step" elicits zero-shot chain-of-thought reasoning. Explicitly references "System-2 tasks" in the abstract.
- **Key result:** Zero-shot CoT increases MultiArith from 17.7% to 78.7% with InstructGPT.

### 10. Wang et al. (2023). "Self-Consistency Improves Chain of Thought Reasoning in Language Models." ICLR 2023.
- **arXiv:** 2203.11171 ✅ VERIFIED
- **Summary:** Proposes sampling multiple reasoning paths and selecting the most consistent answer, improving CoT with a "deliberative" aggregation step.
- **Key result:** +17.9% on GSM8K, +11.0% on SVAMP over greedy CoT.

### 11. Ouyang et al. (2024). "Multi-Step Reasoning with Large Language Models, a Survey."
- **arXiv:** 2407.11511 ✅ VERIFIED
- **Summary:** Surveys CoT against multi-stage methods (ToT, ReAct, etc.) using a generate-evaluate-control taxonomy. Covers math, logic, and robotics reasoning.

### 12. Qin et al. (2024). "Beyond Chain-of-Thought: A Survey of Chain-of-X Paradigms for LLMs."
- **arXiv:** 2404.15676 ✅ VERIFIED
- **Summary:** Compares CoT to Chain-of-X variants (chain-of-verification, chain-of-knowledge, etc.), categorizing extensions beyond linear step-by-step prompting.

---

## Category 4: Dual-Process Theory (Kahneman) Applied to AI/ML

### 13. Kahneman (2011). *Thinking, Fast and Slow.* Farrar, Straus and Giroux.
- **Summary:** The foundational book defining System 1 (fast, intuitive) and System 2 (slow, deliberate) cognitive processes. The theoretical basis for dual-process approaches in AI.

### 14. Kamruzzaman & Kim (2024). "Prompting Techniques for Reducing Social Bias in LLMs through System 1 and System 2 Cognitive Processes."
- **arXiv:** 2404.17218 ✅ VERIFIED (Accepted at RANLP 2025)
- **Summary:** Directly applies dual-process prompting to bias mitigation: System 1 prompts for intuitive responses, System 2 prompts for deliberate reasoning. Achieves up to 33% bias reduction.
- **Key result:** System 2 deliberate prompting reduces social bias more effectively than standard CoT.

### 15. Zhang et al. (2025). "Leveraging Dual Process Theory in Language Agent Framework for Real-time Simultaneous Human-AI Collaboration."
- **arXiv:** 2502.11882 ✅ VERIFIED (Accepted at ACL 2025)
- **Summary:** DPT-Agent integrates System 1 (fast FSM/code-as-policy) and System 2 (ToM/reflection) for LLMs in real-time tasks. Outperforms baselines in human-AI collaboration.
- **Key result:** Demonstrates practical dual-process architecture for LLM agents.

### 16. Conway-Smith & West (2022). "System-1 and System-2 Realized within the Common Model of Cognition." AAAI 2022 Fall Symposium.
- **arXiv:** 2305.09091 ✅ VERIFIED
- **Summary:** Unifies System 1/2 as a spectrum within computational cognition models. Provides theoretical grounding for implementing dual-process in AI architectures.

---

## Category 5: "Thinking Slow" / Deliberate Reasoning in Neural Networks

### 17. Anthony, Tian & Barber (2017). "Thinking Fast and Slow with Deep Learning and Tree Search." NeurIPS 2017.
- **arXiv:** 1705.08439 ✅ VERIFIED
- **Summary:** Pioneering work combining neural networks (fast/System 1) with tree search (slow/System 2) in reinforcement learning. Explicitly inspired by Kahneman.
- **Key result:** Outperforms pure neural and pure search baselines on Hex game.

### 18. Chen et al. (2019). "Deep Reasoning Networks: Thinking Fast and Slow."
- **arXiv:** 1906.00855 ✅ VERIFIED
- **Summary:** Combines fast generative decoding with slow logic/constraint reasoning for tasks like Sudoku de-mixing and crystal structure inference.
- **Key result:** Hybrid fast-slow architecture improves constraint satisfaction in neural reasoning.

### 19. Xiong et al. (2024). "Deliberate Reasoning in Language Models as Structure-Aware Planning with an Accurate World Model."
- **arXiv:** 2410.03136 ✅ VERIFIED (Accepted at ACL 2025)
- **Summary:** SWAP framework for multi-step planning using world models, contrasting CoT by using entailment graphs and verification for math/logic tasks.
- **Key result:** Structure-aware deliberate reasoning outperforms standard CoT on multi-step logic.

### 20. Madaan et al. (2023). "Self-Refine: Iterative Refinement with Self-Feedback." NeurIPS 2023.
- **arXiv:** 2303.17651 ✅ VERIFIED
- **Summary:** LLMs iteratively generate, provide self-feedback, and refine outputs without additional training. A practical implementation of System 2-style deliberation.
- **Key result:** ~20% average improvement across reasoning and generation tasks via iterative refinement.

---

## Category 6: Expected Calibration Error (ECE) in LLMs and VLMs

### 21. Guo et al. (2017). "On Calibration of Modern Neural Networks." ICML 2017.
- **arXiv:** 1706.04599 ✅ VERIFIED
- **Summary:** The foundational paper defining and popularizing ECE for deep neural networks. Shows modern deep nets are poorly calibrated and temperature scaling is an effective post-hoc fix.
- **Key result:** Deeper/wider networks are more miscalibrated; temperature scaling is simple and effective.

### 22. Liu et al. (2024). "Full-ECE: A Metric For Token-level Calibration on Large Language Models."
- **arXiv:** 2406.11345 ✅ VERIFIED
- **Summary:** Extends ECE to token-level calibration for LLMs, addressing the unique challenge of auto-regressive generation where per-token confidence matters.
- **Key result:** Proposes Full-ECE metric specifically designed for LLM calibration measurement.

---

## Category 7: Overconfidence and Confident Errors in VLMs

### 23. Groot & Valdenegro-Toro (2024). "Overconfidence is Key: Verbalized Uncertainty Evaluation in Large Language and Vision-Language Models." TrustNLP Workshop @ NAACL 2024.
- **arXiv:** 2405.02917 ✅ VERIFIED | **DOI:** 10.18653/v1/2024.trustnlp-1.13 ✅ VERIFIED
- **Summary:** Evaluates GPT-4V and Gemini Pro Vision on verbalized uncertainty using the Japanese Uncertain Scenes (JUS) dataset. Both models exhibit high calibration errors and predominant overconfidence.
- **Key result:** GPT-4V shows better but still limited self-awareness; both VLMs are systematically overconfident.

### 24. Guan et al. (2024). "HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models." CVPR 2024.
- **arXiv:** 2310.14566 ✅ VERIFIED (web confirmation)
- **Summary:** Comprehensive benchmark (346 images, 1129 questions) testing VLMs for language hallucination and visual illusion. GPT-4V achieves only 31.42% question-pair accuracy.
- **Key result:** Even SOTA VLMs exhibit confident failures; all models below 16% accuracy except GPT-4V at 31%.

### 25. Zhang et al. (2023). "Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models."
- **arXiv:** 2309.01219 ✅ VERIFIED (web confirmation)
- **Summary:** Major survey on LLM hallucination covering detection, explanation, and mitigation. Provides taxonomy of hallucination phenomena relevant to understanding overconfident errors.

### 26. Yin et al. (2024). "Woodpecker: Hallucination Correction for Multimodal Large Language Models." Science China Information Sciences.
- **arXiv:** 2310.16045 ✅ VERIFIED (web confirmation)
- **Summary:** Training-free method for detecting and correcting hallucinations in VLMs through a 5-stage pipeline. Demonstrates post-hoc correction of confident errors.
- **Key result:** 30.66% improvement in accuracy on POPE benchmark over MiniGPT-4.

---

## Supplementary: Key VLM/LLM Model References

### 27. Liu et al. (2023). "Visual Instruction Tuning." NeurIPS 2023.
- **arXiv:** 2304.08485 ✅ VERIFIED
- **Summary:** Introduces LLaVA, the foundational visual instruction tuning approach connecting a vision encoder with LLM via a projection layer. A primary subject of VLM calibration studies.

### 28. Yue et al. (2024). "MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI." CVPR 2024.
- **arXiv:** 2311.16502 ✅ VERIFIED
- **Summary:** Comprehensive multimodal benchmark spanning 30 subjects requiring expert-level reasoning. Used as an evaluation benchmark in VLM calibration and reasoning studies.

---

## Key Findings

### Established
- **CoT prompting significantly improves LLM reasoning** (Wei et al. 2022; Wang et al. 2023; Kojima et al. 2022) — confirmed across dozens of benchmarks and model scales.
- **Modern neural networks are poorly calibrated** (Guo et al. 2017) — a foundational finding that extends to LLMs and VLMs.
- **VLMs exhibit systematic overconfidence** (Groot & Valdenegro-Toro 2024; Guan et al. 2024; Kostumov et al. 2024) — GPT-4V, Gemini, LLaVA all show high ECE and confident wrong answers.

### Emerging
- **Dual-process frameworks for LLM agents** (Zhang et al. 2025; Kamruzzaman & Kim 2024) — System 1/2 architectures showing practical benefits in bias reduction and collaboration.
- **Metacognitive prompting outperforms CoT** (Wang & Zhao 2024) — structured self-evaluation as a new prompting paradigm.
- **Verbalized calibration in VLMs is unreliable** (Xuan et al. 2025) — when VLMs express confidence verbally, it correlates poorly with actual accuracy.

### Open Questions
- **No unified framework** connecting deliberate reasoning depth with calibration improvement in VLMs.
- **Dual-process calibration** — does System 2 prompting actually improve confidence calibration, not just accuracy?
- **Multimodal-specific ECE metrics** are still being developed (Liu et al. 2024 for LLMs; no equivalent for VLMs).
- **Self-reflection for VLM calibration** — can techniques like Reflexion or Self-Refine reduce overconfidence?

---

## Gaps & Opportunities

1. **Dual-process calibration for VLMs**: No paper directly studies whether System 2 prompting improves VLM confidence calibration (not just accuracy).
2. **ECE under deliberation**: How does multi-stage reasoning affect calibration error? Does "thinking more" reduce overconfidence?
3. **Metacognitive prompting for VLMs**: Wang & Zhao (2024) tested on text-only; extension to vision-language is unexplored.
4. **Overconfidence-aware prompting**: Designing prompts that specifically target calibration rather than just task accuracy.
5. **Benchmark gap**: No benchmark specifically measures the calibration-reasoning trade-off under dual-process prompting for VLMs.
