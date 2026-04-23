from __future__ import annotations

import argparse
import os
import subprocess
import sys

from .tasks import TASKS
from .time_utils import now_timestamp_compact


def main() -> None:
    ap = argparse.ArgumentParser(description="Run inference for all 4 tasks and export submissions.")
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

    ts = args.timestamp.strip() or now_timestamp_compact()

    # Run each task as a separate python module invocation to isolate memory spikes a bit.
    for task in sorted(TASKS.keys()):
        cmd = [
            sys.executable,
            "-m",
            "2026.src.experiments.run_task_inference",
            "--task",
            task,
            "--model_id",
            args.model_id,
            "--repo_root",
            args.repo_root,
            "--out_root",
            args.out_root,
            "--timestamp",
            ts,
            "--run_name",
            args.run_name,
            "--prompt_version",
            args.prompt_version,
            "--image_pixels",
            args.image_pixels,
            "--max_pixels",
            str(args.max_pixels),
            "--min_pixels",
            str(args.min_pixels),
            "--torch_dtype",
            args.torch_dtype,
            "--api_base_url",
            args.api_base_url,
            "--api_model_name",
            args.api_model_name,
            "--api_key",
            args.api_key,
            "--api_timeout_seconds",
            str(args.api_timeout_seconds),
        ]
        if args.local_files_only:
            cmd.append("--local_files_only")
        if args.ocr_enabled:
            cmd.append("--ocr_enabled")
        if args.max_samples:
            cmd.extend(["--max_samples", str(args.max_samples)])

        print(f"=== {task} ===")
        subprocess.run(cmd, check=True)

    folder_name = ts if not args.run_name else f"{ts}_{args.run_name}"
    print(os.path.abspath(os.path.join(args.out_root, "visual_mcq", folder_name)))
    print(os.path.abspath(os.path.join(args.out_root, "textual_mcq", folder_name)))
    print(os.path.abspath(os.path.join(args.out_root, "visual_openqa", folder_name)))
    print(os.path.abspath(os.path.join(args.out_root, "textual_openqa", folder_name)))


if __name__ == "__main__":
    main()
