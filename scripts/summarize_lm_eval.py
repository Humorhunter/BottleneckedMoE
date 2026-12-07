"""Print a small teacher-vs-student table from lm-eval result files."""

import argparse
import glob
import json
import os
from typing import Dict, Optional

PREFERRED_METRICS = [
    "acc_norm",
    "acc",
    "exact_match",
    "f1",
    "mcc",
    "pass@1",
    "word_perplexity",
    "byte_perplexity",
    "bits_per_byte",
    "perplexity",
]


def find_results(path: str) -> Optional[str]:
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        return None
    candidates = []
    for pattern in ("results_*.json", "**/results_*.json", "*.json", "**/*.json"):
        candidates.extend(glob.glob(os.path.join(path, pattern), recursive=True))
    candidates = [
        item
        for item in set(candidates)
        if os.path.basename(item) not in {"run_config.json"}
        and os.path.basename(item) != "results.json"
    ]
    if not candidates:
        fallback = os.path.join(path, "results.json")
        return fallback if os.path.isfile(fallback) else None
    return max(candidates, key=os.path.getmtime)


def load_results(path: str) -> Dict[str, dict]:
    result_file = find_results(path)
    if result_file is None:
        return {}
    with open(result_file) as handle:
        payload = json.load(handle)
    results = payload.get("results", payload)
    return {
        task: metrics
        for task, metrics in results.items()
        if isinstance(metrics, dict) and task != "configs"
    }


def numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def format_value(value) -> str:
    if not numeric(value):
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True)
    args = parser.parse_args()

    teacher = load_results(args.teacher)
    student = load_results(args.student)
    tasks = sorted(set(teacher) | set(student))
    if not tasks:
        print("[summary] no lm-eval result files found")
        return

    all_metrics = set()
    for results in (teacher, student):
        for metrics in results.values():
            all_metrics.update(
                key
                for key, value in metrics.items()
                if numeric(value) and not key.endswith("_stderr")
            )
    ordered_metrics = [m for m in PREFERRED_METRICS if m in all_metrics]
    ordered_metrics += sorted(all_metrics - set(ordered_metrics))

    header = f"{'task':<24} {'metric':<18} {'teacher':>12} {'student':>12}"
    print(header)
    print("-" * len(header))
    for task in tasks:
        for metric in ordered_metrics:
            teacher_value = teacher.get(task, {}).get(metric)
            student_value = student.get(task, {}).get(metric)
            if teacher_value is None and student_value is None:
                continue
            print(
                f"{task:<24} {metric:<18} "
                f"{format_value(teacher_value):>12} "
                f"{format_value(student_value):>12}"
            )


if __name__ == "__main__":
    main()
