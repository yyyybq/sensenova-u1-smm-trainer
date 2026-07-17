"""Convert Bagel-style parquet shards to train_u1 Arrow schema.

Input schema supported:
- image: binary bytes (required)
- captions: string OR caption: string (required)

Output schema:
- sample_id: string
- caption: string
- think: string (nullable, always null)
- image: binary

This converter streams row-groups to avoid loading huge shards into memory.

Usage:
  python -m train_u1.scripts.convert_bagel_parquet_to_u1 \
    --input /path/to/text_to_image_2m \
    --output artifacts/u1_data/text_to_image_2m_u1 \
    --glob '*.parquet'

  # smoke subset
  python -m train_u1.scripts.convert_bagel_parquet_to_u1 \
    --input /path/to/text_to_image_2m/data_1024_10K__data_000000.parquet \
    --output artifacts/u1_data/smoke \
    --max-rows 512
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _iter_input_files(input_path: Path, glob_pattern: str) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"input not found: {input_path}")
    files = sorted(input_path.glob(glob_pattern))
    if not files:
        raise RuntimeError(f"no files matched: {input_path}/{glob_pattern}")
    return files


def _pick_caption_column(columns: list[str]) -> str:
    if "caption" in columns:
        return "caption"
    if "captions" in columns:
        return "captions"
    raise RuntimeError(f"missing caption column; got columns={columns}")


def _normalize_caption(raw: object) -> str:
    """Normalize caption payload to plain text.

    Some datasets store a JSON string in `captions`, e.g.
    '{"caption": "..."}'. This function extracts the textual field.
    """
    if raw is None:
        return ""
    if not isinstance(raw, str):
        return str(raw)

    text = raw.strip()
    if not text:
        return ""

    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                for key in ("caption", "prompt", "text"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except Exception:
            pass
    return text


def convert_one_file(src: Path, dst: Path, max_rows: int | None = None) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(src))
    schema_cols = pf.schema_arrow.names
    if "image" not in schema_cols:
        raise RuntimeError(f"{src}: missing image column")
    caption_col = _pick_caption_column(schema_cols)

    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    total = 0

    try:
        for rg_idx in range(pf.num_row_groups):
            if max_rows is not None and total >= max_rows:
                break

            table = pf.read_row_group(rg_idx, columns=["image", caption_col])
            if max_rows is not None and total + table.num_rows > max_rows:
                table = table.slice(0, max_rows - total)

            images = table.column("image")
            raw_captions = table.column(caption_col)

            sample_ids = [f"{src.stem}-{total + i:08d}" for i in range(table.num_rows)]
            think = [None] * table.num_rows
            captions = [_normalize_caption(v.as_py()) for v in raw_captions]

            out_table = pa.table(
                {
                    "sample_id": pa.array(sample_ids, type=pa.string()),
                    "caption": pa.array(captions, type=pa.string()),
                    "think": pa.array(think, type=pa.string()),
                    "image": images,
                }
            )

            if writer is None:
                writer = pq.ParquetWriter(str(dst), out_table.schema, compression="zstd")
            writer.write_table(out_table)
            total += out_table.num_rows
    finally:
        if writer is not None:
            writer.close()

    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Bagel parquet to train_u1 parquet schema")
    ap.add_argument("--input", required=True, type=Path, help="Input parquet file or directory")
    ap.add_argument("--output", required=True, type=Path, help="Output parquet file or directory")
    ap.add_argument("--glob", default="*.parquet", help="Glob for input directory mode")
    ap.add_argument("--max-rows", type=int, default=None, help="Limit total rows per input shard")
    args = ap.parse_args()

    in_files = _iter_input_files(args.input, args.glob)

    if args.output.suffix == ".parquet":
        if len(in_files) != 1:
            raise RuntimeError("output is file but input has multiple files")
        out_files = [args.output]
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        out_files = [args.output / f"{p.stem}_u1.parquet" for p in in_files]

    grand_total = 0
    for src, dst in zip(in_files, out_files):
        n = convert_one_file(src, dst, max_rows=args.max_rows)
        print(f"[ok] {src} -> {dst} ({n} rows)")
        grand_total += n

    print(f"[done] converted {len(in_files)} shard(s), total rows={grand_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
