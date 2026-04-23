from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TaskName = Literal[
    "visual_mcq",
    "textual_mcq",
    "visual_openqa",
    "textual_openqa",
]


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    # Human readable label
    label: str
    # Submission kind determines required JSON fields.
    submission_kind: Literal["mcq", "openqa"]


TASKS: dict[TaskName, TaskSpec] = {
    "visual_mcq": TaskSpec(
        name="visual_mcq",
        label="ImageCLEF2026 Visual MCQ",
        submission_kind="mcq",
    ),
    "textual_mcq": TaskSpec(
        name="textual_mcq",
        label="ImageCLEF2026 Textual MCQ",
        submission_kind="mcq",
    ),
    "visual_openqa": TaskSpec(
        name="visual_openqa",
        label="ImageCLEF2026 Visual OpenQA",
        submission_kind="openqa",
    ),
    "textual_openqa": TaskSpec(
        name="textual_openqa",
        label="ImageCLEF2026 Textual OpenQA",
        submission_kind="openqa",
    ),
}

