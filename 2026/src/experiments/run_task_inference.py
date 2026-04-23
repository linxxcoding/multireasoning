from __future__ import annotations

import argparse
import json
import os
from typing import Any, Optional

from .export_submission import export_mcq_items, export_openqa_items
from .json_utils import atomic_write_json, ensure_dir
from .tasks import TASKS, TaskName
from .time_utils import is_timestamp_compact, now_timestamp_compact
from .validate_submission import validate
from .vlm_infer import VlmConfig, VlmRunner, set_hf_mirror_env


def _load_parquet(parquet_path: str):
    from datasets import load_dataset

    return load_dataset("parquet", data_files={"test": parquet_path})["test"]


def _task_to_parquet(repo_root: str, task: TaskName) -> str:
    def p(*parts: str) -> str:
        return os.path.join(repo_root, *parts)

    if task == "visual_mcq":
        return p("data", "mcq_visual", "data", "test-00000-of-00001.parquet")
    if task == "textual_mcq":
        return p("data", "mcq_textual", "data", "test-00000-of-00001.parquet")
    if task == "visual_openqa":
        return p("data", "openqa_visual", "data", "test-00000-of-00001.parquet")
    return p("data", "openqa_textual", "data", "test-00000-of-00001.parquet")


def _write_intermediate(path: str, items: list[dict[str, Any]]) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
    atomic_write_json(path, items)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run inference for one task and export a submission.")
    ap.add_argument("--task", required=True, choices=sorted(TASKS.keys()))
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--repo_root", default=".")
    ap.add_argument("--out_root", default="submissions")
    ap.add_argument("--timestamp", default="")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--prompt_version", default="baseline_v1")
    ap.add_argument("--ocr_enabled", action="store_true")
    ap.add_argument("--image_pixels", default="unknown")
    ap.add_argument("--max_samples", type=int, default=0, help="0 means full dataset")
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

    task: TaskName = args.task
    spec = TASKS[task]

    set_hf_mirror_env()

    parquet = _task_to_parquet(args.repo_root, task)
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

    intermediate: list[dict[str, Any]] = []
    for ex in ds:
        qid = ex["question_id"]
        language = ex.get("language", "unknown") or "unknown"
        subject = ex.get("subject", "unknown") or "unknown"
        image = ex.get("image")

        if spec.submission_kind == "mcq":
            pred = runner.predict_mcq(image=image, language=language, subject=subject)
            intermediate.append(
                {"question_id": qid, "language": language, "prediction": pred}
            )
        else:
            ans = runner.predict_openqa(image=image, language=language, subject=subject)
            intermediate.append({"question_id": qid, "language": language, "answers": [ans]})

    timestamp = args.timestamp.strip() or now_timestamp_compact()
    if not is_timestamp_compact(timestamp):
        raise ValueError("timestamp must match YYYYMMDD_HHMMSS")
    run_name = args.run_name.strip()
    folder_name = timestamp if not run_name else f"{timestamp}_{run_name}"
    out_dir = os.path.join(args.out_root, task, folder_name)
    ensure_dir(out_dir)

    intermediate_path = os.path.join(out_dir, "pred_intermediate.json")
    _write_intermediate(intermediate_path, intermediate)

    if spec.submission_kind == "mcq":
        submission = export_mcq_items(intermediate, schema="question_id_answer_key")
        submission_schema = "question_id_answer_key"
    else:
        submission = export_openqa_items(intermediate, schema="question_id_answer_key")
        submission_schema = "openqa_question_id_answers"

    submission_path = os.path.join(out_dir, "submission.json")
    atomic_write_json(submission_path, submission)

    # meta/summary/log
    meta = {
        "task": task,
        "timestamp": timestamp,
        "run_name": run_name,
        "model": args.model_id,
        "dataset_parquet": os.path.abspath(parquet),
        "prompt_version": args.prompt_version,
        "ocr_enabled": bool(args.ocr_enabled),
        "image_pixels": str(args.image_pixels),
        "num_samples": len(submission),
        "submission_format_target": "ai4media_upload_format",
        "schema": submission_schema,
    }
    atomic_write_json(os.path.join(out_dir, "meta.json"), meta)
    atomic_write_json(
        os.path.join(out_dir, "summary.json"),
        {**meta, "metrics": {}},
    )
    with open(os.path.join(out_dir, "run.log"), "w", encoding="utf-8") as f:
        for k, v in meta.items():
            f.write(f"{k}={v}\n")
        f.write(f"intermediate={os.path.abspath(intermediate_path)}\n")
        f.write(f"submission={os.path.abspath(submission_path)}\n")

    # Validation (schema-aware)
    if spec.submission_kind == "mcq":
        validate(submission_path, "question_id_answer_key")
    else:
        validate(submission_path, "openqa_question_id_answers")

    print(os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
