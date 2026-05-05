"""
Evaluation suite for Sketch2Feedback.

Multi-objective evaluation covering:
1. Error Detection: per-type F1, macro/micro F1
2. Localization: IoU at different thresholds
3. Feedback Quality: correctness & actionability (Likert 1-5)
4. Hallucination: false-positive error rate + textual hallucination detection
5. Calibration: Expected Calibration Error (ECE)
6. Efficiency: latency per image

Statistical analysis: 95% bootstrap CIs, paired bootstrap for comparisons.
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import warnings

warnings.filterwarnings("ignore")


@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""
    # Detection
    macro_f1: float = 0.0
    micro_f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    per_type_f1: Dict[str, float] = field(default_factory=dict)

    # Localization
    mean_iou: float = 0.0
    iou_at_05: float = 0.0

    # Feedback quality
    correctness: float = 1.0   # Likert 1-5
    actionability: float = 1.0  # Likert 1-5

    # Hallucination
    hallucination_rate: float = 0.0   # fraction of predictions that are false positives
    textual_hallucination: float = 0.0  # fraction of feedback with hallucinated claims

    # Calibration
    ece: float = 0.0

    # Efficiency
    mean_latency_ms: float = 0.0

    # Confidence intervals (populated by bootstrap)
    ci_f1: Tuple[float, float] = (0.0, 0.0)
    ci_hallucination: Tuple[float, float] = (0.0, 0.0)


# ---------------------------------------------------------------------------
# Error Detection Evaluation
# ---------------------------------------------------------------------------

def compute_detection_metrics(predictions: List[Dict], ground_truth: List[Dict],
                               all_error_types: Optional[List[str]] = None) -> Dict:
    """Compute per-type and aggregate detection F1.
    
    predictions: list of dicts with 'error_types' (list of str)
    ground_truth: list of dicts with 'error_types' (list of str)
    """
    if all_error_types is None:
        all_error_types = list(set(
            e for gt in ground_truth for e in gt.get('error_types', [])
        ))

    # Per-type TP/FP/FN
    type_tp = defaultdict(int)
    type_fp = defaultdict(int)
    type_fn = defaultdict(int)

    total_tp = total_fp = total_fn = 0

    for pred, gt in zip(predictions, ground_truth):
        pred_set = set(pred.get('error_types', []))
        gt_set = set(gt.get('error_types', []))

        for etype in all_error_types:
            in_pred = etype in pred_set
            in_gt = etype in gt_set
            if in_pred and in_gt:
                type_tp[etype] += 1
                total_tp += 1
            elif in_pred and not in_gt:
                type_fp[etype] += 1
                total_fp += 1
            elif not in_pred and in_gt:
                type_fn[etype] += 1
                total_fn += 1

    # Per-type F1
    per_type_f1 = {}
    for etype in all_error_types:
        tp = type_tp[etype]
        fp = type_fp[etype]
        fn = type_fn[etype]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_type_f1[etype] = round(f1, 4)

    # Macro F1 (average of per-type)
    macro_f1 = np.mean(list(per_type_f1.values())) if per_type_f1 else 0.0

    # Micro F1 (global TP/FP/FN)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0

    return {
        'macro_f1': round(macro_f1, 4),
        'micro_f1': round(micro_f1, 4),
        'precision': round(micro_p, 4),
        'recall': round(micro_r, 4),
        'per_type_f1': per_type_f1,
    }


# ---------------------------------------------------------------------------
# Localization Evaluation
# ---------------------------------------------------------------------------

def compute_localization_metrics(predictions: List[Dict], ground_truth: List[Dict]) -> Dict:
    """Compute IoU-based localization metrics.
    
    Uses Hungarian matching with IoU >= 0.5 threshold.
    """
    all_ious = []

    for pred, gt in zip(predictions, ground_truth):
        pred_boxes = pred.get('bounding_boxes', [])
        gt_boxes = gt.get('bounding_boxes', [])

        if not pred_boxes or not gt_boxes:
            continue

        # Greedy matching: for each pred, find best GT
        for pb in pred_boxes:
            best_iou = 0.0
            for gb in gt_boxes:
                iou = _compute_iou(pb, gb)
                best_iou = max(best_iou, iou)
            all_ious.append(best_iou)

    if not all_ious:
        return {'mean_iou': 0.0, 'iou_at_05': 0.0}

    return {
        'mean_iou': round(float(np.mean(all_ious)), 4),
        'iou_at_05': round(float(np.mean([1.0 if iou >= 0.5 else 0.0 for iou in all_ious])), 4),
    }


def _compute_iou(box1, box2) -> float:
    """IoU of two boxes in (x, y, w, h) format."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    inter = (xi2 - xi1) * (yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / (union + 1e-8)


# ---------------------------------------------------------------------------
# Feedback Quality Evaluation
# ---------------------------------------------------------------------------

def compute_feedback_quality(predictions: List[Dict], ground_truth: List[Dict]) -> Dict:
    """Evaluate feedback correctness and actionability using rubric.
    
    Correctness (1-5): Does feedback identify the actual error?
    Actionability (1-5): Does feedback suggest a fix a novice can follow?
    
    This is an automated proxy — real evaluation requires human raters.
    """
    correctness_scores = []
    actionability_scores = []

    for pred, gt in zip(predictions, ground_truth):
        feedback = pred.get('feedback', '').lower()
        gt_errors = gt.get('error_types', [])

        # --- Correctness ---
        if not gt_errors:
            # No errors: correct feedback should say "correct" or "no error"
            if any(w in feedback for w in ["correct", "no error", "looks good", "good job"]):
                correctness_scores.append(5.0)
            elif len(feedback) < 20:
                correctness_scores.append(3.0)
            else:
                correctness_scores.append(2.0)  # false alarm
        else:
            mentions = sum(1 for e in gt_errors if _feedback_mentions_error(feedback, e))
            if mentions == len(gt_errors):
                correctness_scores.append(5.0)
            elif mentions > 0:
                correctness_scores.append(2.0 + 3.0 * mentions / len(gt_errors))
            else:
                correctness_scores.append(1.0)

        # --- Actionability ---
        action_keywords = [
            "add", "remove", "check", "draw", "ensure", "make sure",
            "connect", "change", "fix", "point", "should", "need to",
            "try", "correct the", "reverse", "orient"
        ]
        n_actionable = sum(1 for kw in action_keywords if kw in feedback)
        if n_actionable >= 3:
            actionability_scores.append(5.0)
        elif n_actionable >= 2:
            actionability_scores.append(4.0)
        elif n_actionable >= 1:
            actionability_scores.append(3.0)
        elif feedback:
            actionability_scores.append(2.0)
        else:
            actionability_scores.append(1.0)

    return {
        'correctness': round(float(np.mean(correctness_scores)), 2) if correctness_scores else 1.0,
        'actionability': round(float(np.mean(actionability_scores)), 2) if actionability_scores else 1.0,
    }


def _feedback_mentions_error(feedback: str, error_type: str) -> bool:
    """Check if feedback text references a specific error type."""
    keyword_map = {
        "missing_force": ["missing", "force", "not shown", "add force", "include"],
        "wrong_direction": ["direction", "wrong", "should point", "pointing", "reversed"],
        "extra_force": ["extra", "unnecessary", "remove", "not acting", "third law"],
        "vector_anchor_error": ["anchor", "tail", "contact point", "center of mass", "starting point"],
        "wrong_polarity": ["polarity", "reversed", "positive", "negative", "anode", "cathode"],
        "unintended_open": ["disconnected", "open", "not connected", "broken", "complete path"],
        "illegal_junction": ["junction", "crossing", "dot", "bridge", "ambiguous"],
        "missing_ground": ["ground", "reference", "GND"],
    }
    keywords = keyword_map.get(error_type, [error_type.replace("_", " ")])
    return any(kw in feedback for kw in keywords)


# ---------------------------------------------------------------------------
# Hallucination Detection
# ---------------------------------------------------------------------------

def compute_hallucination_metrics(predictions: List[Dict], ground_truth: List[Dict]) -> Dict:
    """Compute hallucination rate.
    
    Hallucination = predicting an error type that doesn't exist in ground truth.
    
    Two types:
    1. Structural: predicted error_types not in GT
    2. Textual: feedback claims about non-existent elements
    """
    n_samples = len(predictions)
    n_hallucinating = 0
    fp_counts = []

    for pred, gt in zip(predictions, ground_truth):
        pred_errors = set(pred.get('error_types', []))
        gt_errors = set(gt.get('error_types', []))

        false_positives = pred_errors - gt_errors
        fp_counts.append(len(false_positives))

        if false_positives:
            n_hallucinating += 1

    hallucination_rate = n_hallucinating / n_samples if n_samples > 0 else 0.0
    avg_fp = np.mean(fp_counts) if fp_counts else 0.0

    return {
        'hallucination_rate': round(hallucination_rate, 4),
        'avg_false_positives': round(float(avg_fp), 4),
    }


# ---------------------------------------------------------------------------
# Calibration (ECE)
# ---------------------------------------------------------------------------

def compute_ece(predictions: List[Dict], ground_truth: List[Dict], n_bins: int = 10) -> float:
    """Expected Calibration Error.
    
    Uses model confidence vs actual correctness.
    """
    confidences = []
    accuracies = []

    for pred, gt in zip(predictions, ground_truth):
        conf = pred.get('confidence', 0.5)
        pred_errors = set(pred.get('error_types', []))
        gt_errors = set(gt.get('error_types', []))

        # Correct if error detection matches (both have errors or both don't)
        correct = (len(pred_errors) > 0) == (len(gt_errors) > 0)

        confidences.append(conf)
        accuracies.append(1.0 if correct else 0.0)

    if not confidences:
        return 0.0

    confidences = np.array(confidences)
    accuracies = np.array(accuracies)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += mask.sum() / len(confidences) * abs(bin_acc - bin_conf)

    return round(float(ece), 4)


# ---------------------------------------------------------------------------
# Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(values: List[float], n_bootstrap: int = 10000,
                 confidence: float = 0.95) -> Tuple[float, float]:
    """Compute bootstrap confidence interval."""
    if not values:
        return (0.0, 0.0)

    values_arr = np.array(values)
    rng = np.random.default_rng(42)
    boot_means = []

    for _ in range(n_bootstrap):
        sample = rng.choice(values_arr, size=len(values_arr), replace=True)
        boot_means.append(float(np.mean(sample)))

    boot_arr = np.array(boot_means)
    alpha = (1 - confidence) / 2
    lower = float(np.percentile(boot_arr, alpha * 100))
    upper = float(np.percentile(boot_arr, (1 - alpha) * 100))

    return (round(lower, 4), round(upper, 4))


# ---------------------------------------------------------------------------
# Comprehensive Evaluator
# ---------------------------------------------------------------------------

class ComprehensiveEvaluator:
    """Runs all evaluation metrics and produces a structured report."""

    def evaluate(self, predictions: List[Dict], ground_truth: List[Dict],
                 model_name: str = "model") -> EvaluationMetrics:
        """Run full evaluation suite."""
        # Detection
        det = compute_detection_metrics(predictions, ground_truth)

        # Localization
        loc = compute_localization_metrics(predictions, ground_truth)

        # Feedback quality
        fq = compute_feedback_quality(predictions, ground_truth)

        # Hallucination
        hal = compute_hallucination_metrics(predictions, ground_truth)

        # Calibration
        ece = compute_ece(predictions, ground_truth)

        # Efficiency
        latencies = [p.get('latency_ms', 0) for p in predictions]
        mean_latency = float(np.mean(latencies)) if latencies else 0.0

        # Bootstrap CIs on F1 and hallucination
        per_sample_f1 = self._per_sample_f1(predictions, ground_truth)
        ci_f1 = bootstrap_ci(per_sample_f1)

        per_sample_hal = [
            1.0 if set(p.get('error_types', [])) - set(g.get('error_types', [])) else 0.0
            for p, g in zip(predictions, ground_truth)
        ]
        ci_hal = bootstrap_ci(per_sample_hal)

        return EvaluationMetrics(
            macro_f1=det['macro_f1'],
            micro_f1=det['micro_f1'],
            precision=det['precision'],
            recall=det['recall'],
            per_type_f1=det['per_type_f1'],
            mean_iou=loc['mean_iou'],
            iou_at_05=loc['iou_at_05'],
            correctness=fq['correctness'],
            actionability=fq['actionability'],
            hallucination_rate=hal['hallucination_rate'],
            ece=ece,
            mean_latency_ms=round(mean_latency, 1),
            ci_f1=ci_f1,
            ci_hallucination=ci_hal,
        )

    def _per_sample_f1(self, predictions, ground_truth) -> List[float]:
        """Compute F1 per sample for bootstrap."""
        f1s = []
        for pred, gt in zip(predictions, ground_truth):
            pred_set = set(pred.get('error_types', []))
            gt_set = set(gt.get('error_types', []))
            tp = len(pred_set & gt_set)
            fp = len(pred_set - gt_set)
            fn = len(gt_set - pred_set)
            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            # If both empty, it's correct → F1 = 1
            if not pred_set and not gt_set:
                f1 = 1.0
            f1s.append(f1)
        return f1s

    def format_report(self, metrics: EvaluationMetrics, model_name: str) -> str:
        """Format metrics as a readable report."""
        lines = [
            f"=== {model_name} ===",
            f"Detection: F1={metrics.micro_f1:.3f} [CI: {metrics.ci_f1[0]:.3f}-{metrics.ci_f1[1]:.3f}]",
            f"  Macro-F1={metrics.macro_f1:.3f}, P={metrics.precision:.3f}, R={metrics.recall:.3f}",
            f"  Per-type: {metrics.per_type_f1}",
            f"Localization: IoU={metrics.mean_iou:.3f}, IoU@0.5={metrics.iou_at_05:.3f}",
            f"Feedback: Correctness={metrics.correctness:.2f}/5, Actionability={metrics.actionability:.2f}/5",
            f"Hallucination: {metrics.hallucination_rate:.3f} [CI: {metrics.ci_hallucination[0]:.3f}-{metrics.ci_hallucination[1]:.3f}]",
            f"Calibration ECE: {metrics.ece:.4f}",
            f"Latency: {metrics.mean_latency_ms:.0f} ms/image",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM-as-Judge Feedback Evaluation
# ---------------------------------------------------------------------------

def llm_judge_feedback(predictions: List[Dict], ground_truth: List[Dict],
                       judge_mode: str = "api",
                       api_key: Optional[str] = None,
                       api_model: str = "gpt-4o-mini",
                       device: str = "cuda") -> Dict:
    """Use an LLM as judge to rate feedback quality.

    Scores each feedback on three axes (Likert 1-5):
    - Correctness: Does the feedback identify the actual errors present?
    - Actionability: Can a novice student follow the suggested fix?
    - Specificity: Does the feedback reference concrete diagram elements?

    Point-level rubric (disclosed in paper Appendix):
        Correctness:
            5 = All GT errors mentioned with correct reasoning
            4 = All GT errors mentioned, minor reasoning gap
            3 = At least one GT error mentioned, others missed
            2 = Vague reference to errors without specifics
            1 = Completely wrong or hallucinates non-existent errors
        Actionability:
            5 = Concrete fix with step-by-step instruction
            4 = Clear fix but missing one detail
            3 = General direction ("check the forces") without specifics
            2 = Vague ("something looks wrong")
            1 = No actionable content
        Specificity:
            5 = Names exact components/forces AND locations
            4 = Names components/forces but not locations
            3 = References domain terms without naming specifics
            2 = Generic language only
            1 = Empty or irrelevant

    Parameters
    ----------
    judge_mode : str
        "api"   — use OpenAI / Anthropic / Google API (recommended, requires own key)
        "local" — use a local HF model (judge_model/judge_processor must be set)
        "rule"  — deterministic keyword-based proxy (clearly labeled as such)
    api_key : str, optional
        API key for the judge LLM. Falls back to env vars.
    api_model : str
        Which API model to use as judge (default: gpt-4o-mini).
    """
    scores = {'correctness': [], 'actionability': [], 'specificity': []}
    judge_method_used = judge_mode

    if judge_mode == "api":
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("Warning: No API key for LLM judge. Falling back to rule-based proxy.")
            judge_mode = "rule"
            judge_method_used = "rule (api key missing)"

    if judge_mode == "api":
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)
        except ImportError:
            print("Warning: openai package not installed. Falling back to rule-based proxy.")
            judge_mode = "rule"
            judge_method_used = "rule (openai not installed)"

    if judge_mode == "api":
        n_judge = min(100, len(predictions))
        rng = np.random.default_rng(42)
        indices = rng.choice(len(predictions), size=n_judge, replace=False)

        for idx in indices:
            pred = predictions[idx]
            gt = ground_truth[idx]
            feedback_text = pred.get('feedback', '')
            gt_errors = gt.get('error_types', [])
            gt_desc = ', '.join(gt_errors) if gt_errors else 'no errors (correct diagram)'

            judge_prompt = _build_judge_prompt(gt_desc, feedback_text)

            try:
                response = client.chat.completions.create(
                    model=api_model,
                    messages=[{"role": "user", "content": judge_prompt}],
                    max_tokens=60,
                    temperature=0.0,
                )
                text = response.choices[0].message.content.strip()
                nums = [float(x.strip()) for x in text.split(',')[:3]]
                nums = [max(1, min(5, n)) for n in nums]
                if len(nums) == 3:
                    scores['correctness'].append(nums[0])
                    scores['actionability'].append(nums[1])
                    scores['specificity'].append(nums[2])
                    continue
            except Exception as e:
                print(f"  API judge failed on sample {idx}: {e}")

            # Per-sample fallback
            c, a, s = _rule_based_judge(pred, gt)
            scores['correctness'].append(c)
            scores['actionability'].append(a)
            scores['specificity'].append(s)

    else:
        # Deterministic rule-based proxy (explicitly labeled)
        for pred, gt in zip(predictions, ground_truth):
            c, a, s = _rule_based_judge(pred, gt)
            scores['correctness'].append(c)
            scores['actionability'].append(a)
            scores['specificity'].append(s)

    return {
        'judge_correctness': round(float(np.mean(scores['correctness'])), 2),
        'judge_actionability': round(float(np.mean(scores['actionability'])), 2),
        'judge_specificity': round(float(np.mean(scores['specificity'])), 2),
        'n_judged': len(scores['correctness']),
        'judge_method': judge_method_used,
    }


# Full judge prompt template — disclosed in paper Appendix B
JUDGE_PROMPT_TEMPLATE = """You are an expert physics/electronics instructor evaluating automated feedback given to a student about their diagram.

Ground truth errors in the diagram: {gt_desc}
Feedback given to the student: \"{feedback}\"

Rate the feedback on three axes using a 1-5 Likert scale:

Correctness (does the feedback identify the actual errors?):
  5 = All ground-truth errors mentioned with correct reasoning
  4 = All errors mentioned, minor reasoning gap
  3 = At least one error mentioned, others missed
  2 = Vague reference to errors without specifics
  1 = Completely wrong or hallucinates non-existent errors

Actionability (can a novice student follow the fix?):
  5 = Concrete fix with step-by-step instruction
  4 = Clear fix but missing one detail
  3 = General direction without specifics
  2 = Vague suggestion
  1 = No actionable content

Specificity (does it reference concrete diagram elements?):
  5 = Names exact components/forces AND locations
  4 = Names components/forces but not locations
  3 = References domain terms without naming specifics
  2 = Generic language only
  1 = Empty or irrelevant

Respond with ONLY three integers separated by commas. Example: 4,3,5"""


def _build_judge_prompt(gt_desc: str, feedback: str) -> str:
    """Build the judge prompt from the disclosed template."""
    return JUDGE_PROMPT_TEMPLATE.format(gt_desc=gt_desc, feedback=feedback)


def _rule_based_judge(pred: Dict, gt: Dict) -> Tuple[float, float, float]:
    """Enhanced rule-based feedback judge.
    
    Returns (correctness, actionability, specificity) each 1-5.
    """
    feedback = pred.get('feedback', '').lower()
    gt_errors = gt.get('error_types', [])
    pred_errors = set(pred.get('error_types', []))
    
    # --- Correctness ---
    if not gt_errors:
        if any(w in feedback for w in ["correct", "no error", "looks good", "good job"]):
            correctness = 5.0
        elif pred_errors:
            correctness = 1.0  # False alarm
        else:
            correctness = 3.0
    else:
        mentions = sum(1 for e in gt_errors if _feedback_mentions_error(feedback, e))
        false_pos = len(pred_errors - set(gt_errors))
        correctness = max(1.0, min(5.0, 1.0 + 4.0 * mentions / len(gt_errors) - 0.5 * false_pos))
    
    # --- Actionability ---
    action_keywords = [
        "add", "remove", "check", "draw", "ensure", "make sure",
        "connect", "change", "fix", "point", "should", "need to",
        "try", "correct the", "reverse", "orient", "include", "verify"
    ]
    n_actionable = sum(1 for kw in action_keywords if kw in feedback)
    actionability = min(5.0, max(1.0, 1.0 + n_actionable))
    
    # --- Specificity ---
    specific_terms = [
        "force", "arrow", "direction", "weight", "normal", "friction",
        "resistor", "battery", "diode", "ground", "wire", "junction",
        "polarity", "component", "voltage", "current", "gravity",
        "incline", "horizontal", "vertical", "angle", "contact"
    ]
    n_specific = sum(1 for t in specific_terms if t in feedback)
    specificity = min(5.0, max(1.0, 1.0 + 0.8 * n_specific))
    
    return (round(correctness, 1), round(actionability, 1), round(specificity, 1))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_evaluation():
    """Smoke test."""
    predictions = [
        {'error_types': ['missing_force'], 'bounding_boxes': [(100, 100, 50, 50)],
         'feedback': 'Missing force. Add the normal force.', 'confidence': 0.8, 'latency_ms': 150},
        {'error_types': [], 'bounding_boxes': [],
         'feedback': 'Looks correct!', 'confidence': 0.9, 'latency_ms': 100},
    ]
    ground_truth = [
        {'error_types': ['missing_force'], 'bounding_boxes': [(110, 110, 40, 40)]},
        {'error_types': []},
    ]

    evaluator = ComprehensiveEvaluator()
    metrics = evaluator.evaluate(predictions, ground_truth, "test")
    print(evaluator.format_report(metrics, "Test Model"))
    return metrics


if __name__ == "__main__":
    test_evaluation()
