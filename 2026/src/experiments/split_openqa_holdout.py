from __future__ import annotations

import argparse
import os
import random
from typing import Any

from .json_utils import atomic_write_json, ensure_dir


def _load_train(task: str, repo_root: str):
    from datasets import load_dataset

    if task == "visual_openqa":
        files: str | list[str] = [
            os.path.join(
                repo_root, "data", "openqa_visual", "data", "train-00000-of-00002.parquet"
            ),
            os.path.join(
                repo_root, "data", "openqa_visual", "data", "train-00001-of-00002.parquet"
            ),
        ]
    elif task == "textual_openqa":
        files = os.path.join(
            repo_root, "data", "openqa_textual", "data", "train-00000-of-00001.parquet"
        )
    else:
        raise ValueError("task must be visual_openqa or textual_openqa")

    return load_dataset("parquet", data_files={"train": files})["train"]


def _split_indices_by_language(ds, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    by_language: dict[str, list[int]] = {}
    for idx, ex in enumerate(ds):
        lang = ex.get("language", "unknown") or "unknown"
        by_language.setdefault(str(lang), []).append(idx)

    rng = random.Random(seed)
    train_indices: list[int] = []
    holdout_indices: list[int] = []

    for language in sorted(by_language.keys()):
        indices = by_language[language][:]
        rng.shuffle(indices)

        group_size = len(indices)
        holdout_size = int(round(group_size * val_ratio))
        if group_size > 1:
            holdout_size = max(1, min(group_size - 1, holdout_size))
        else:
            holdout_size = 1

        holdout_indices.extend(indices[:holdout_size])
        train_indices.extend(indices[holdout_size:])

    train_indices.sort()
    holdout_indices.sort()
    return train_indices, holdout_indices


def _language_counts(ds) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ex in ds:
        lang = ex.get("language", "unknown") or "unknown"
        counts[str(lang)] = counts.get(str(lang), 0) + 1
    return dict(sorted(counts.items()))


def _write_manifest(
    path: str,
    *,
    task: str,
    seed: int,
    val_ratio: float,
    train_ds,
    holdout_ds,
    train_indices: list[int],
    holdout_indices: list[int],
) -> None:
    manifest: dict[str, Any] = {
        "task": task,
        "seed": seed,
        "val_ratio": val_ratio,
        "train_num_samples": len(train_ds),
        "holdout_num_samples": len(holdout_ds),
        "train_language_counts": _language_counts(train_ds),
        "holdout_language_counts": _language_counts(holdout_ds),
        "train_indices": train_indices,
        "holdout_indices": holdout_indices,
        "train_question_ids": [str(x["question_id"]) for x in train_ds],
        "holdout_question_ids": [str(x["question_id"]) for x in holdout_ds],
    }
    atomic_write_json(path, manifest)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Create a fixed train/holdout split for OpenQA using language-stratified sampling."
    )
    ap.add_argument("--task", required=True, choices=["visual_openqa", "textual_openqa"])
    ap.add_argument("--repo_root", default=".")
    ap.add_argument("--out_root", default=os.path.join("data", "splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    args = ap.parse_args()

    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")

    ds = _load_train(args.task, args.repo_root)
    train_indices, holdout_indices = _split_indices_by_language(
        ds, val_ratio=args.val_ratio, seed=args.seed
    )

    train_ds = ds.select(train_indices)
    holdout_ds = ds.select(holdout_indices)

    out_dir = os.path.join(args.out_root, args.task, f"seed{args.seed}_val{args.val_ratio:g}")
    ensure_dir(out_dir)

    train_path = os.path.join(out_dir, "train.parquet")
    holdout_path = os.path.join(out_dir, "holdout.parquet")
    manifest_path = os.path.join(out_dir, "manifest.json")

    train_ds.to_parquet(train_path)
    holdout_ds.to_parquet(holdout_path)
    _write_manifest(
        manifest_path,
        task=args.task,
        seed=args.seed,
        val_ratio=args.val_ratio,
        train_ds=train_ds,
        holdout_ds=holdout_ds,
        train_indices=train_indices,
        holdout_indices=holdout_indices,
    )

    print(os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
