from __future__ import annotations

import argparse
import json
import os
from typing import Any


def _load_parquet_dataset(parquet_path: str):
    """
    Lazy import datasets so this module can be imported without it.
    """
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files={"test": parquet_path})["test"]
    return ds


def _predict_dummy(example: dict[str, Any]) -> str:
    """
    Placeholder baseline:
    - Always returns "A" (valid format)
    This is intentionally simple to validate the end-to-end submission pipeline.
    """
    return "A"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a dummy baseline for Visual MCQ.")
    ap.add_argument("--parquet", required=True, help="Path to mcq_visual test parquet.")
    ap.add_argument(
        "--out_file",
        required=True,
        help="Intermediate predictions JSON (question_id, prediction, language).",
    )
    args = ap.parse_args()

    ds = _load_parquet_dataset(args.parquet)
    out: list[dict[str, Any]] = []
    for ex in ds:
        out.append(
            {
                "question_id": ex["question_id"],
                "language": ex.get("language", ""),
                "prediction": _predict_dummy(ex),
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)) or ".", exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(out)} predictions to: {os.path.abspath(args.out_file)}")


if __name__ == "__main__":
    main()
