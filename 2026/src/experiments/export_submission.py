from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal

from .json_utils import atomic_write_json, ensure_dir
from .tasks import TASKS, TaskName
from .time_utils import is_timestamp_compact, now_timestamp_compact


SubmissionSchema = Literal["question_id_answer_key", "id_prediction_language"]


@dataclass(frozen=True)
class ExportConfig:
    task: TaskName
    timestamp: str
    run_name: str
    out_root: str
    schema: SubmissionSchema
    model: str
    dataset: str
    prompt_version: str
    ocr_enabled: bool
    image_pixels: str


def _normalise_mcq_answer(answer: str) -> str:
    a = str(answer).strip().upper()
    if a in {"A", "B", "C", "D", "E"}:
        return a
    return "A"


def export_mcq_items(
    items: Iterable[dict[str, Any]],
    *,
    schema: SubmissionSchema,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        qid = it["question_id"]
        lang = it.get("language", "")
        pred = _normalise_mcq_answer(it["prediction"])
        if schema == "question_id_answer_key":
            out.append({"question_id": qid, "answer_key": pred})
        else:
            # Starter-kit format_checker expects (id, prediction, language)
            out.append({"id": qid, "prediction": pred, "language": lang})
    return out


def export_openqa_items(
    items: Iterable[dict[str, Any]],
    *,
    schema: SubmissionSchema,
) -> list[dict[str, Any]]:
    if schema != "question_id_answer_key":
        raise ValueError("OpenQA exporter currently supports only question_id-based schema.")
    out: list[dict[str, Any]] = []
    for it in items:
        qid = it["question_id"]
        answers = it["answers"]
        lang = it.get("language", "")
        out.append({"question_id": qid, "answers": answers, "language": lang})
    return out


def _read_json_list(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON list (or {'data': [...]})")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Export submissions in the recommended folder layout.")
    ap.add_argument("--task", required=True, choices=sorted(TASKS.keys()))
    ap.add_argument("--pred_file", required=True, help="Path to intermediate predictions JSON.")
    ap.add_argument("--out_root", default="submissions", help="Root output directory.")
    ap.add_argument(
        "--timestamp",
        default="",
        help="Timestamp folder name. Must be YYYYMMDD_HHMMSS. Defaults to current time.",
    )
    ap.add_argument("--run_name", default="", help="Optional suffix appended after timestamp.")
    ap.add_argument(
        "--schema",
        default="question_id_answer_key",
        choices=["question_id_answer_key", "id_prediction_language"],
        help="Submission schema to export.",
    )
    ap.add_argument("--model", default="unknown")
    ap.add_argument("--dataset", default="unknown")
    ap.add_argument("--prompt_version", default="unknown")
    ap.add_argument("--ocr_enabled", action="store_true")
    ap.add_argument("--image_pixels", default="unknown")
    args = ap.parse_args()

    task: TaskName = args.task
    spec = TASKS[task]

    timestamp = args.timestamp.strip() or now_timestamp_compact()
    if not is_timestamp_compact(timestamp):
        raise ValueError("timestamp must match YYYYMMDD_HHMMSS")
    run_name = args.run_name.strip()
    folder_name = timestamp if not run_name else f"{timestamp}_{run_name}"
    out_dir = os.path.join(args.out_root, task, folder_name)
    ensure_dir(out_dir)

    cfg = ExportConfig(
        task=task,
        timestamp=timestamp,
        run_name=run_name,
        out_root=os.path.abspath(args.out_root),
        schema=args.schema,
        model=args.model,
        dataset=args.dataset,
        prompt_version=args.prompt_version,
        ocr_enabled=bool(args.ocr_enabled),
        image_pixels=str(args.image_pixels),
    )

    intermediate = _read_json_list(args.pred_file)

    if spec.submission_kind == "mcq":
        submission = export_mcq_items(intermediate, schema=args.schema)
    else:
        submission = export_openqa_items(intermediate, schema=args.schema)

    submission_path = os.path.join(out_dir, "submission.json")
    meta_path = os.path.join(out_dir, "meta.json")
    summary_path = os.path.join(out_dir, "summary.json")
    log_path = os.path.join(out_dir, "run.log")

    atomic_write_json(submission_path, submission)
    atomic_write_json(meta_path, asdict(cfg))
    atomic_write_json(
        summary_path,
        {
            "task": task,
            "timestamp": timestamp,
            "run_name": run_name,
            "schema": args.schema,
            "num_samples": len(submission),
            "model": args.model,
            "dataset": args.dataset,
            "prompt_version": args.prompt_version,
            "ocr_enabled": bool(args.ocr_enabled),
            "image_pixels": str(args.image_pixels),
            "metrics": {},
        },
    )

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"task={task}\n")
        f.write(f"timestamp={timestamp}\n")
        f.write(f"run_name={run_name}\n")
        f.write(f"schema={args.schema}\n")
        f.write(f"model={args.model}\n")
        f.write(f"dataset={args.dataset}\n")
        f.write(f"prompt_version={args.prompt_version}\n")
        f.write(f"ocr_enabled={bool(args.ocr_enabled)}\n")
        f.write(f"image_pixels={str(args.image_pixels)}\n")
        f.write(f"pred_file={os.path.abspath(args.pred_file)}\n")
        f.write(f"submission={os.path.abspath(submission_path)}\n")

    print(os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
