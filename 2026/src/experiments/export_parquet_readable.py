from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_parquet_dataset(parquet_path: str):
    from datasets import load_dataset

    return load_dataset("parquet", data_files={"data": parquet_path})["data"]


def normalise_filename(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return cleaned[:120] or "item"


def write_preview_html(rows: list[dict[str, Any]], out_file: Path) -> None:
    cards: list[str] = []
    for row in rows:
        fields = []
        for key, value in row.items():
            if key == "image_path":
                continue
            fields.append(
                f"<div><strong>{html.escape(str(key))}</strong>: {html.escape(str(value))}</div>"
            )

        cards.append(
            (
                "<article class='card'>"
                f"<img src='{html.escape(str(row['image_path']))}' alt='question image' />"
                f"<div class='meta'>{''.join(fields)}</div>"
                "</article>"
            )
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Parquet Preview</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f4ee;
      --panel: #fffdf8;
      --text: #1f2328;
      --muted: #6b7280;
      --line: #e7dcc8;
      --accent: #b55d37;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      background: linear-gradient(180deg, #f7f1e4 0%, var(--bg) 100%);
      color: var(--text);
    }}
    header {{
      padding: 24px 28px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,0.8);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
    }}
    h1 {{ margin: 0; font-size: 24px; }}
    p {{ margin: 8px 0 0; color: var(--muted); }}
    main {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
      gap: 18px;
      padding: 24px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 10px 30px rgba(32, 24, 12, 0.06);
    }}
    img {{
      display: block;
      width: 100%;
      height: auto;
      background: #fff;
    }}
    .meta {{
      padding: 14px 16px 18px;
      font-size: 14px;
      line-height: 1.5;
    }}
    .meta strong {{
      color: var(--accent);
    }}
  </style>
</head>
<body>
  <header>
    <h1>Parquet Preview</h1>
    <p>{html.escape(str(len(rows)))} samples exported. Images are stored locally beside this file.</p>
  </header>
  <main>
    {''.join(cards)}
  </main>
</body>
</html>"""

    out_file.write_text(page, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a parquet dataset into readable local files.")
    ap.add_argument("--parquet", required=True, help="Path to parquet file.")
    ap.add_argument("--out_dir", required=True, help="Output directory.")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional sample limit. 0 means export all rows.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    ensure_dir(images_dir)

    ds = load_parquet_dataset(args.parquet)
    if args.limit and args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    metadata_jsonl = out_dir / "metadata.jsonl"
    metadata_csv = out_dir / "metadata.csv"
    summary_json = out_dir / "summary.json"
    preview_html = out_dir / "preview.html"

    rows_for_preview: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    with metadata_jsonl.open("w", encoding="utf-8") as jsonl_file:
        for index, item in enumerate(ds):
            item_id = str(item.get("question_id", f"row_{index:06d}"))
            image = item["image"]
            image_name = f"{normalise_filename(item_id)}.png"
            image_path = images_dir / image_name
            image.save(image_path)

            record = {key: value for key, value in item.items() if key != "image"}
            record["image_path"] = str(Path("images") / image_name)

            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            csv_rows.append(record)
            rows_for_preview.append(record)

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with metadata_csv.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    write_preview_html(rows_for_preview, preview_html)
    summary_json.write_text(
        json.dumps(
            {
                "parquet": str(Path(args.parquet).resolve()),
                "out_dir": str(out_dir.resolve()),
                "num_rows": len(csv_rows),
                "files": {
                    "metadata_jsonl": str(metadata_json.resolve()) if False else str(metadata_jsonl.resolve()),
                    "metadata_csv": str(metadata_csv.resolve()),
                    "preview_html": str(preview_html.resolve()),
                    "images_dir": str(images_dir.resolve()),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(str(out_dir.resolve()))


if __name__ == "__main__":
    main()

