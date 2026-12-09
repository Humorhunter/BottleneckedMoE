import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


NON_METRIC_KEYS = {"alias", "name", "sample_len", "sample_count"}


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _split_metric_key(key: str):
    if "," in key:
        metric, filter_name = key.rsplit(",", 1)
        return metric, filter_name
    return key, "none"


def _mean(values: Iterable[float]) -> Optional[float]:
    values = [float(value) for value in values]
    if not values:
        return None
    return sum(values) / len(values)


def _task_summary(task_name: str, task_data: Dict[str, Any]) -> Dict[str, Any]:
    metrics: Dict[str, float] = {}
    metric_filters: Dict[str, str] = {}
    for key, value in task_data.items():
        if key in NON_METRIC_KEYS:
            continue
        numeric = _as_float(value)
        if numeric is None:
            continue
        metric, filter_name = _split_metric_key(key)
        out_key = metric if filter_name == "none" else f"{metric}[{filter_name}]"
        metrics[out_key] = numeric
        metric_filters[out_key] = filter_name

    primary_metric = None
    for candidate in ("acc_norm", "acc", "exact_match", "f1"):
        if candidate in metrics:
            primary_metric = candidate
            break
    if primary_metric is None:
        for candidate in metrics:
            if not candidate.endswith("_stderr"):
                primary_metric = candidate
                break

    summary = {
        "alias": task_data.get("alias", task_name),
        "sample_len": task_data.get("sample_len"),
        "metrics": metrics,
        "primary_metric": primary_metric,
        "primary_score": metrics.get(primary_metric) if primary_metric else None,
    }
    if metric_filters:
        summary["metric_filters"] = metric_filters
    return summary


def _stage_summary(
    stage: str, stage_dir: str
) -> Optional[Dict[str, Any]]:
    results_path = os.path.join(stage_dir, "results.json")
    if not os.path.isfile(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    task_results = payload.get("results", {})
    tasks = {
        task_name: _task_summary(task_name, task_data)
        for task_name, task_data in task_results.items()
    }

    metric_values: Dict[str, List[float]] = {}
    primary_scores: List[float] = []
    for task in tasks.values():
        for metric, value in task["metrics"].items():
            metric_values.setdefault(metric, []).append(value)
        if task["primary_score"] is not None:
            primary_scores.append(task["primary_score"])

    averages = {
        metric: _mean(values) for metric, values in metric_values.items()
    }
    return {
        "stage": stage,
        "results_file": results_path,
        "tasks": tasks,
        "average": {
            "num_tasks": len(tasks),
            "metrics": averages,
            "primary_score": _mean(primary_scores),
        },
    }


def _rows(stages: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for stage, stage_data in stages.items():
        for task_name, task_data in stage_data["tasks"].items():
            for metric, value in task_data["metrics"].items():
                rows.append(
                    {
                        "stage": stage,
                        "task": task_name,
                        "metric": metric,
                        "value": value,
                    }
                )
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize lm-eval results for plotting."
    )
    parser.add_argument("--lm-eval-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--stages", nargs="*", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stages:
        stage_names = [stage for stage in args.stages if stage]
    elif os.path.isdir(args.lm_eval_dir):
        stage_names = sorted(
            name
            for name in os.listdir(args.lm_eval_dir)
            if os.path.isdir(os.path.join(args.lm_eval_dir, name))
        )
    else:
        stage_names = []

    stages: Dict[str, Dict[str, Any]] = {}
    for stage in stage_names:
        stage_dir = os.path.join(args.lm_eval_dir, stage)
        summary = _stage_summary(stage, stage_dir)
        if summary is not None:
            stages[stage] = summary

    all_tasks = sorted(
        {
            task_name
            for stage_data in stages.values()
            for task_name in stage_data["tasks"]
        }
    )
    summary = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lm_eval_dir": os.path.abspath(args.lm_eval_dir),
        "tasks": all_tasks,
        "stages": stages,
        "rows": _rows(stages),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(
        f"[lm-eval] summary -> {args.output} "
        f"(stages={list(stages)}, tasks={all_tasks})",
        flush=True,
    )


if __name__ == "__main__":
    main()
