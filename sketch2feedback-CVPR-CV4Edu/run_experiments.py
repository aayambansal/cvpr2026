"""
Experiment runner for Sketch2Feedback.

Runs all models (Grammar+VLM, E2E-LMM, Vision-only) on both benchmarks
(FBD-10, Circuit-10) and produces comprehensive evaluation results.

Usage:
    python run_experiments.py [--use-vlm] [--use-api] [--n-samples N]
"""

import argparse
import json
import os
import time
import numpy as np
from PIL import Image
from typing import Dict, List, Any

from src.grammar_pipeline import GrammarInTheLoopPipeline
from src.baselines import EndToEndLMM, VisionOnlyDetector
from src.evaluation import ComprehensiveEvaluator


def load_dataset(data_dir: str, n_samples: int = None, split: str = None) -> List[Dict]:
    """Load a dataset from metadata.json."""
    metadata_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Dataset not found: {metadata_path}")

    with open(metadata_path) as f:
        dataset = json.load(f)

    # Filter by split if specified
    if split:
        dataset = [d for d in dataset if d.get('split', 'train') == split]

    # Limit samples
    if n_samples and n_samples < len(dataset):
        dataset = dataset[:n_samples]

    # Resolve image paths
    for item in dataset:
        img_path = os.path.join(data_dir, item['image_path'])
        item['full_image_path'] = img_path

    return dataset


def run_grammar_pipeline(dataset: List[Dict], diagram_type: str,
                          use_vlm: bool = False) -> List[Dict]:
    """Run grammar-in-the-loop pipeline on dataset."""
    pipeline = GrammarInTheLoopPipeline(use_vlm=use_vlm)
    results = []

    for item in dataset:
        try:
            image = np.array(Image.open(item['full_image_path']).convert('RGB'))

            # Build scenario key from metadata
            scenario_key = {}
            if 'forces' in item:
                scenario_key['required_forces'] = item['forces']
                scenario_key['max_forces'] = len(item['forces']) + 1
            if 'components' in item:
                scenario_key['required_components'] = item['components']

            result = pipeline.process_diagram(image, diagram_type, scenario_key)
            results.append(result)

        except Exception as e:
            print(f"  Error processing {item.get('image_path', '?')}: {e}")
            results.append({
                'error_types': [],
                'bounding_boxes': [],
                'feedback': 'Processing failed.',
                'confidence': 0.0,
                'latency_ms': 0,
            })

    return results


def run_e2e_lmm(dataset: List[Dict], diagram_type: str,
                 use_api: bool = False) -> List[Dict]:
    """Run end-to-end LMM baseline on dataset."""
    model = EndToEndLMM(use_api=use_api)
    results = []

    for item in dataset:
        try:
            image = Image.open(item['full_image_path']).convert('RGB')
            pred = model.predict(image, diagram_type)
            results.append({
                'error_types': pred.error_types,
                'bounding_boxes': list(pred.bounding_boxes),
                'feedback': pred.feedback,
                'confidence': pred.confidence,
                'latency_ms': pred.latency_ms,
            })
        except Exception as e:
            print(f"  Error processing {item.get('image_path', '?')}: {e}")
            results.append({
                'error_types': [],
                'bounding_boxes': [],
                'feedback': 'Processing failed.',
                'confidence': 0.0,
                'latency_ms': 0,
            })

    return results


def run_vision_only(dataset: List[Dict], diagram_type: str) -> List[Dict]:
    """Run vision-only baseline on dataset."""
    model = VisionOnlyDetector()
    results = []

    for item in dataset:
        try:
            image = Image.open(item['full_image_path']).convert('RGB')
            pred = model.predict(image, diagram_type)
            results.append({
                'error_types': pred.error_types,
                'bounding_boxes': list(pred.bounding_boxes),
                'feedback': pred.feedback,
                'confidence': pred.confidence,
                'latency_ms': pred.latency_ms,
            })
        except Exception as e:
            print(f"  Error processing {item.get('image_path', '?')}: {e}")
            results.append({
                'error_types': [],
                'bounding_boxes': [],
                'feedback': 'Processing failed.',
                'confidence': 0.0,
                'latency_ms': 0,
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Run Sketch2Feedback experiments")
    parser.add_argument("--use-vlm", action="store_true", help="Use real VLM for grammar pipeline")
    parser.add_argument("--use-api", action="store_true", help="Use OpenAI API for E2E baseline")
    parser.add_argument("--n-samples", type=int, default=None, help="Limit samples per dataset")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    evaluator = ComprehensiveEvaluator()

    # Datasets to evaluate
    benchmarks = [
        ("FBD-10", "data/fbd_10", "fbd"),
        ("Circuit-10", "data/circuit_10", "circuit"),
    ]

    # Models to evaluate
    models = {
        "Grammar+VLM": lambda ds, dt: run_grammar_pipeline(ds, dt, use_vlm=args.use_vlm),
        "E2E-LMM": lambda ds, dt: run_e2e_lmm(ds, dt, use_api=args.use_api),
        "Vision-Only": lambda ds, dt: run_vision_only(ds, dt),
    }

    all_results = {}

    for bench_name, data_dir, diagram_type in benchmarks:
        print(f"\n{'='*60}")
        print(f"Benchmark: {bench_name}")
        print(f"{'='*60}")

        try:
            dataset = load_dataset(data_dir, n_samples=args.n_samples, split=args.split)
        except FileNotFoundError as e:
            print(f"  Skipping {bench_name}: {e}")
            continue

        print(f"  Loaded {len(dataset)} samples (split={args.split})")

        ground_truth = []
        for item in dataset:
            gt = {
                'error_types': item.get('error_types', []),
                'bounding_boxes': [a['bbox'] for a in item.get('annotations', [])
                                   if a.get('error_type') is not None],
            }
            ground_truth.append(gt)

        for model_name, model_fn in models.items():
            print(f"\n  Running {model_name}...")
            start = time.time()

            predictions = model_fn(dataset, diagram_type)

            elapsed = time.time() - start
            print(f"  Completed in {elapsed:.1f}s")

            # Evaluate
            metrics = evaluator.evaluate(predictions, ground_truth, model_name)
            report = evaluator.format_report(metrics, f"{model_name} on {bench_name}")
            print(f"\n{report}")

            # Store results
            key = f"{bench_name}_{model_name}"
            all_results[key] = {
                'benchmark': bench_name,
                'model': model_name,
                'n_samples': len(dataset),
                'metrics': {
                    'macro_f1': metrics.macro_f1,
                    'micro_f1': metrics.micro_f1,
                    'precision': metrics.precision,
                    'recall': metrics.recall,
                    'per_type_f1': metrics.per_type_f1,
                    'mean_iou': metrics.mean_iou,
                    'iou_at_05': metrics.iou_at_05,
                    'correctness': metrics.correctness,
                    'actionability': metrics.actionability,
                    'hallucination_rate': metrics.hallucination_rate,
                    'ece': metrics.ece,
                    'mean_latency_ms': metrics.mean_latency_ms,
                    'ci_f1': metrics.ci_f1,
                    'ci_hallucination': metrics.ci_hallucination,
                },
                'predictions': predictions,
            }

    # Save results
    results_path = os.path.join(args.output_dir, "experiment_results.json")
    # Save without predictions for compact output
    compact = {k: {kk: vv for kk, vv in v.items() if kk != 'predictions'}
                for k, v in all_results.items()}
    with open(results_path, 'w') as f:
        json.dump(compact, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Generate comparison table
    _generate_comparison_table(all_results, args.output_dir)


def _generate_comparison_table(all_results: Dict, output_dir: str):
    """Generate a CSV comparison table."""
    import csv

    csv_path = os.path.join(output_dir, "comparison_table.csv")
    fields = [
        "Benchmark", "Model", "Macro-F1", "Micro-F1", "Precision", "Recall",
        "Correctness", "Actionability", "Halluc. Rate", "ECE", "Latency (ms)"
    ]

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)

        for key, data in all_results.items():
            m = data['metrics']
            writer.writerow([
                data['benchmark'], data['model'],
                f"{m['macro_f1']:.3f}", f"{m['micro_f1']:.3f}",
                f"{m['precision']:.3f}", f"{m['recall']:.3f}",
                f"{m['correctness']:.2f}", f"{m['actionability']:.2f}",
                f"{m['hallucination_rate']:.3f}", f"{m['ece']:.4f}",
                f"{m['mean_latency_ms']:.0f}",
            ])

    print(f"Comparison table saved to {csv_path}")


if __name__ == "__main__":
    main()
