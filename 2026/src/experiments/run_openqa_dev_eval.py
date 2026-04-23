from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from .json_utils import atomic_write_json, ensure_dir
from .time_utils import is_timestamp_compact, now_timestamp_compact
from .validate_submission import validate
from .vlm_infer import VlmConfig, VlmRunner, set_hf_mirror_env


def _load_parquet(parquet_path: str):
    from datasets import load_dataset

    return load_dataset("parquet", data_files={"dev": parquet_path})["dev"]


def _task_to_dev_parquet(repo_root: str, task: str) -> str:
    if task == "visual_openqa":
        return os.path.join(repo_root, "data", "openqa_visual", "data", "dev-00000-of-00001.parquet")
    if task == "textual_openqa":
        return os.path.join(repo_root, "data", "openqa_textual", "data", "dev-00000-of-00001.parquet")
    raise ValueError("task must be visual_openqa or textual_openqa")


def _build_gold_and_pred(ds, runner: VlmRunner):
    gold: list[dict[str, Any]] = []
    pred: list[dict[str, Any]] = []

    for ex in ds:
        qid = ex["question_id"]
        language = ex.get("language", "unknown") or "unknown"
        subject = ex.get("subject", "unknown") or "unknown"
        image = ex["image"]
        answer = str(ex.get("answer", "") or "")

        generated = runner.predict_openqa(image=image, language=language, subject=subject)

        gold.append(
            {
                "question_id": qid,
                "answers": [answer],
                "language": language,
            }
        )
        pred.append(
            {
                "question_id": qid,
                "answers": [generated],
                "language": language,
            }
        )

    return gold, pred


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenQA dev inference and compute official metrics.")
    ap.add_argument("--task", required=True, choices=["visual_openqa", "textual_openqa"])
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--repo_root", default=".")
    ap.add_argument("--out_root", default="submissions")
    ap.add_argument("--timestamp", default="")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--prompt_version", default="baseline_v1")
    ap.add_argument("--image_pixels", default="unknown")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--batch_size_comet", type=int, default=32)
    ap.add_argument("--max_pixels", type=int, default=0)
    ap.add_argument("--min_pixels", type=int, default=0)
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--api_base_url", default="")
    ap.add_argument("--api_model_name", default="")
    ap.add_argument("--api_key", default="")
    ap.add_argument("--api_timeout_seconds", type=int, default=600)
    ap.add_argument(
        "--torch_dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    args = ap.parse_args()

    timestamp = args.timestamp.strip() or now_timestamp_compact()
    if not is_timestamp_compact(timestamp):
        raise ValueError("timestamp must match YYYYMMDD_HHMMSS")
    run_name = args.run_name.strip() or "dev_eval"
    folder_name = f"{timestamp}_{run_name}"
    out_dir = os.path.join(args.out_root, args.task, folder_name)
    ensure_dir(out_dir)

    set_hf_mirror_env()
    parquet = _task_to_dev_parquet(args.repo_root, args.task)
    ds = _load_parquet(parquet)
    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    runner = VlmRunner(
        VlmConfig(
            model_id=args.model_id,
            prompt_version=args.prompt_version,
            torch_dtype=args.torch_dtype,
            device_map="auto",
            max_pixels=args.max_pixels or None,
            min_pixels=args.min_pixels or None,
            local_files_only=bool(args.local_files_only),
            api_base_url=args.api_base_url,
            api_model_name=args.api_model_name,
            api_key=args.api_key,
            api_timeout_seconds=args.api_timeout_seconds,
        )
    )

    started = time.time()
    gold, pred = _build_gold_and_pred(ds, runner)
    runtime_seconds = round(time.time() - started, 2)

    submission_path = os.path.join(out_dir, "submission.json")
    gold_path = os.path.join(out_dir, "gold_dev.json")
    metrics_path = os.path.join(out_dir, "metrics.json")
    meta_path = os.path.join(out_dir, "meta.json")
    summary_path = os.path.join(out_dir, "summary.json")
    log_path = os.path.join(out_dir, "run.log")

    atomic_write_json(submission_path, pred)
    atomic_write_json(gold_path, gold)

    validate(submission_path, "openqa_question_id_answers")

    import importlib.util
    import pathlib

    eval_path = pathlib.Path(args.repo_root) / "2026" / "src" / "evaluation" / "evaluate_qa.py"
    spec = importlib.util.spec_from_file_location("imageclef_eval_qa", eval_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load evaluation module from {eval_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    items = mod.load_input_data(gold_path, submission_path)
    metrics = mod.evaluate_openqa(items, batch_size_comet=args.batch_size_comet)
    atomic_write_json(metrics_path, metrics)

    meta = {
        "task": args.task,
        "timestamp": timestamp,
        "run_name": run_name,
        "model": args.model_id,
        "dataset_parquet": os.path.abspath(parquet),
        "prompt_version": args.prompt_version,
        "image_pixels": args.image_pixels,
        "num_samples": len(pred),
        "runtime_seconds": runtime_seconds,
        "schema": "openqa_question_id_answers",
        "eval_split": "dev",
        "batch_size_comet": args.batch_size_comet,
    }
    atomic_write_json(meta_path, meta)
    atomic_write_json(summary_path, {**meta, "metrics": metrics})

    with open(log_path, "w", encoding="utf-8") as f:
        for k, v in meta.items():
            f.write(f"{k}={v}\n")
        f.write(f"submission={os.path.abspath(submission_path)}\n")
        f.write(f"gold_dev={os.path.abspath(gold_path)}\n")
        f.write(f"metrics={os.path.abspath(metrics_path)}\n")

    print(os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
