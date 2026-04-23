from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DatasetPaths:
    mcq_visual_test: str
    mcq_textual_test: str
    openqa_visual_test: str
    openqa_textual_test: str
    openqa_visual_dev: Optional[str] = None
    openqa_textual_dev: Optional[str] = None


def default_dataset_paths(repo_root: str) -> DatasetPaths:
    """
    Resolve dataset parquet paths under this repository layout.

    Expected downloads under:
      data/mcq_visual/data/test-00000-of-00001.parquet
      data/mcq_textual/data/test-00000-of-00001.parquet
      data/openqa_visual/data/{dev,test}-00000-of-00001.parquet
      data/openqa_textual/data/{dev,test}-00000-of-00001.parquet
    """

    def p(*parts: str) -> str:
        return "\\".join([repo_root.rstrip("\\/"), *parts])

    return DatasetPaths(
        mcq_visual_test=p("data", "mcq_visual", "data", "test-00000-of-00001.parquet"),
        mcq_textual_test=p("data", "mcq_textual", "data", "test-00000-of-00001.parquet"),
        openqa_visual_test=p(
            "data", "openqa_visual", "data", "test-00000-of-00001.parquet"
        ),
        openqa_textual_test=p(
            "data", "openqa_textual", "data", "test-00000-of-00001.parquet"
        ),
        openqa_visual_dev=p(
            "data", "openqa_visual", "data", "dev-00000-of-00001.parquet"
        ),
        openqa_textual_dev=p(
            "data", "openqa_textual", "data", "dev-00000-of-00001.parquet"
        ),
    )

