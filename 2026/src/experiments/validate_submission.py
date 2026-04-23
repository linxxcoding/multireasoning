from __future__ import annotations

import argparse
import json
from typing import Any, Iterable, Literal


Schema = Literal["question_id_answer_key", "id_prediction_language", "openqa_question_id_answers"]


def _load_items(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list) or not data:
        raise ValueError("Submission must be a non-empty JSON list (or {'data': [...]}).")
    if not all(isinstance(x, dict) for x in data):
        raise ValueError("Every item must be a JSON object.")
    return data


def _require_keys(items: Iterable[dict[str, Any]], required: set[str]) -> None:
    for idx, it in enumerate(items):
        missing = required - set(it.keys())
        if missing:
            raise ValueError(f"Item[{idx}] missing keys: {sorted(missing)}")


def _validate_mcq_answer(value: Any) -> None:
    v = str(value).strip().upper()
    if v not in {"A", "B", "C", "D", "E"}:
        raise ValueError(f"Invalid MCQ answer: {value!r} (expected A-E)")


def validate(path: str, schema: Schema) -> dict[str, Any]:
    items = _load_items(path)

    if schema == "question_id_answer_key":
        _require_keys(items, {"question_id", "answer_key"})
        for it in items:
            _validate_mcq_answer(it["answer_key"])
    elif schema == "id_prediction_language":
        _require_keys(items, {"id", "prediction", "language"})
        for it in items:
            _validate_mcq_answer(it["prediction"])
    else:
        _require_keys(items, {"question_id", "answers"})
        for idx, it in enumerate(items):
            if not isinstance(it["answers"], list):
                raise ValueError(f"Item[{idx}].answers must be a list of strings.")

    return {"schema": schema, "num_samples": len(items), "status": "valid"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate submission JSON for a given schema.")
    ap.add_argument("--input_file", required=True)
    ap.add_argument(
        "--schema",
        required=True,
        choices=[
            "question_id_answer_key",
            "id_prediction_language",
            "openqa_question_id_answers",
        ],
    )
    args = ap.parse_args()

    report = validate(args.input_file, args.schema)  # raises on invalid
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

