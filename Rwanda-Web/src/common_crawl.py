"""
Stage 1 — Collect the shared Common Crawl .rw index and fetch 20 WARC records.

Run from the repository root:
    python -m src.common_crawl --index /path/to/index.parquet \
        --output data/bronze --crawl-name CC-MAIN-2026-47 --sample-size 20

The index must be the instructor-provided local Parquet file or directory.
This script does NOT query index.commoncrawl.org.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import duckdb
import requests
from warcio.archiveiterator import ArchiveIterator

LOG = logging.getLogger("rwanda_web.collection")
DEFAULT_BASE = "https://data.commoncrawl.org/"
USER_AGENT = "AIMS-BDA-2026-Rwanda-Web/1.0 (contact: replace-with-real-group-contact@aims.ac.rw)"


def discover_parquet_files(index_path: Path) -> list[Path]:
    """Return Parquet files from a file or recursively from a directory."""
    if not index_path.exists():
        raise FileNotFoundError(f"Index path does not exist: {index_path}")
    if index_path.is_file():
        if index_path.suffix.lower() != ".parquet":
            raise ValueError(f"Expected a .parquet file, got: {index_path}")
        return [index_path]
    files = sorted(index_path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under: {index_path}")
    return files


def quote_paths(paths: list[Path]) -> str:
    """Build a safely quoted DuckDB list of file paths."""
    escaped = [str(p.resolve()).replace("'", "''") for p in paths]
    return "[" + ", ".join("'" + p + "'" for p in escaped) + "]"


def inspect_index(index_path: Path) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Count rows/domains and count the requested zones.

    Zone classification is based on the hostname:
      gov.rw, ac.rw, co.rw, org.rw, and plain .rw (the remaining .rw domains).
    Other .rw subzones such as net.rw, coop.rw and mil.rw are included in
    'other .rw zones', not silently merged into plain .rw.
    """
    parquet_files = discover_parquet_files(index_path)
    con = duckdb.connect()
    paths_sql = quote_paths(parquet_files)

    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({paths_sql}, union_by_name=true)"
    ).fetchdf()["column_name"].tolist()
    required = {"url", "url_host_name", "warc_filename",
                "warc_record_offset", "warc_record_length"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(
            "The Parquet index is missing required columns: "
            + ", ".join(missing)
            + f". Available columns: {columns}"
        )

    summary = con.execute(f"""
        SELECT
            COUNT(*) AS page_rows,
            COUNT(DISTINCT url_host_name) AS unique_domains,
            COUNT(DISTINCT url) AS unique_urls,
            COUNT(*) FILTER (WHERE url IS NULL) AS null_urls,
            COUNT(*) FILTER (WHERE url_host_name IS NULL) AS null_domains
        FROM read_parquet({paths_sql}, union_by_name=true)
    """).fetchone()

    zone_rows = con.execute(f"""
        WITH hosts AS (
            SELECT lower(regexp_replace(url_host_name, '^www\\\\.', '')) AS host
            FROM read_parquet({paths_sql}, union_by_name=true)
            WHERE url_host_name IS NOT NULL
        ),
        classified AS (
            SELECT CASE
                WHEN host = 'gov.rw' OR ends_with(host, '.gov.rw') THEN 'gov.rw'
                WHEN host = 'ac.rw' OR ends_with(host, '.ac.rw') THEN 'ac.rw'
                WHEN host = 'co.rw' OR ends_with(host, '.co.rw') THEN 'co.rw'
                WHEN host = 'org.rw' OR ends_with(host, '.org.rw') THEN 'org.rw'
                WHEN ends_with(host, '.rw')
                     AND length(host) > 3
                     AND length(host) - length(replace(host, '.', '')) = 1
                     THEN 'plain .rw'
                WHEN ends_with(host, '.rw') THEN 'other .rw zones'
                ELSE 'not .rw'
            END AS zone
            FROM hosts
        )
        SELECT zone, COUNT(*) AS page_rows
        FROM classified
        GROUP BY zone
        ORDER BY zone
    """).fetchdf().to_dict(orient="records")

    summary_dict = {
        "index_path": str(index_path.resolve()),
        "parquet_file_count": len(parquet_files),
        "page_rows": int(summary[0]),
        "unique_domains": int(summary[1]),
        "unique_urls": int(summary[2]),
        "null_urls": int(summary[3]),
        "null_domains": int(summary[4]),
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "zone_definition": (
            "gov.rw/ac.rw/co.rw/org.rw include subdomains; plain .rw means "
            "a single-label domain directly under .rw; other .rw zones are separate."
        ),
    }
    con.close()
    return summary_dict, zone_rows, parquet_files


def load_sample(index_path: Path, sample_size: int, seed: int) -> list[dict[str, Any]]:
    """Load a reproducible sample of index rows needed for WARC retrieval."""
    files = discover_parquet_files(index_path)
    con = duckdb.connect()
    paths_sql = quote_paths(files)
    # Sampling is performed by DuckDB, not by downloading/querying the CC index server.
    rows = con.execute(f"""
        SELECT url, url_host_name, warc_filename,
               warc_record_offset, warc_record_length
        FROM read_parquet({paths_sql}, union_by_name=true)
        WHERE url IS NOT NULL
          AND warc_filename IS NOT NULL
          AND warc_record_offset IS NOT NULL
          AND warc_record_length IS NOT NULL
        USING SAMPLE reservoir({int(sample_size)} ROWS) REPEATABLE ({int(seed)})
    """).fetchdf().to_dict(orient="records")
    con.close()
    return rows


def fetch_warc_record(
    warc_filename: str,
    offset: int,
    length: int,
    session: requests.Session,
    base: str = DEFAULT_BASE,
    pause: float = 1.0,
) -> tuple[bytes | None, dict[str, Any]]:
    """
    Fetch one WARC record with an HTTP byte-range request.
    Returns the raw HTTP response payload from the WARC record's content stream,
    plus WARC metadata. The original returned bytes are not decoded or modified.
    """
    offset, length = int(offset), int(length)
    if offset < 0 or length <= 0:
        raise ValueError(f"Invalid WARC byte range: offset={offset}, length={length}")

    url = base.rstrip("/") + "/" + warc_filename.lstrip("/")
    headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
    for attempt in range(4):
        response = session.get(url, headers=headers, timeout=90)
        if response.status_code != 503 or attempt == 3:
            break
        response.close()
        time.sleep(2 ** (attempt + 1))

    response.raise_for_status()

    # A server should honour Range. Refuse a full-file response to avoid
    # accidentally downloading a huge archive.
    if response.status_code != 206:
        raise RuntimeError(
            f"Expected HTTP 206 Partial Content, received {response.status_code}"
        )

    raw_record = None
    metadata: dict[str, Any] = {}
    for record in ArchiveIterator(__import__("io").BytesIO(response.content)):
        if record.rec_type == "response":
            metadata = {
                "warc_target_uri": record.rec_headers.get_header("WARC-Target-URI"),
                "warc_date": record.rec_headers.get_header("WARC-Date"),
                "warc_record_id": record.rec_headers.get_header("WARC-Record-ID"),
                "warc_type": record.rec_type,
                "http_status": getattr(record, "http_headers", None).get_statuscode()
                    if getattr(record, "http_headers", None) else None,
            }
            raw_record = record.content_stream().read()
            break

    time.sleep(max(1.0, float(pause)))
    return raw_record, metadata


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_collection(
    index_path: Path,
    output_dir: Path,
    crawl_name: str,
    sample_size: int = 20,
    seed: int = 42,
    base: str = DEFAULT_BASE,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Inspecting shared Parquet index: %s", index_path)
    summary, zone_counts, parquet_files = inspect_index(index_path)
    summary["crawl_name"] = crawl_name
    write_json(output_dir / "index_summary.json", summary)

    with (output_dir / "zone_counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["zone", "page_rows"])
        writer.writeheader()
        writer.writerows(zone_counts)

    LOG.info("Index rows: %s; unique domains: %s",
             summary["page_rows"], summary["unique_domains"])
    LOG.info("Parquet files inspected: %s", len(parquet_files))

    sample = load_sample(index_path, sample_size, seed)
    if len(sample) < sample_size:
        LOG.warning("Only %s eligible index rows were available for the sample.", len(sample))

    records_dir = output_dir / "sample_warc_records" / f"crawl={crawl_name}"
    records_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    manifest = []

    for i, row in enumerate(sample, start=1):
        entry = {
            "sample_number": i,
            "url": row["url"],
            "url_host_name": row["url_host_name"],
            "warc_filename": row["warc_filename"],
            "warc_record_offset": int(row["warc_record_offset"]),
            "warc_record_length": int(row["warc_record_length"]),
            "status": "pending",
        }
        try:
            raw_html, warc_meta = fetch_warc_record(
                entry["warc_filename"],
                entry["warc_record_offset"],
                entry["warc_record_length"],
                session=session,
                base=base,
                pause=1.0,
            )
            if raw_html is None:
                entry["status"] = "no_response_record_found"
            else:
                # Store bytes exactly as read from the WARC content stream.
                record_path = records_dir / f"record_{i:02d}.html"
                record_path.write_bytes(raw_html)
                entry["raw_file"] = str(record_path)
                entry["raw_bytes"] = len(raw_html)
                entry["warc_metadata"] = warc_meta
                entry["url_matches_warc_target"] = (
                    warc_meta.get("warc_target_uri") == entry["url"]
                )
                entry["status"] = "fetched"
                if not entry["url_matches_warc_target"]:
                    entry["status"] = "fetched_target_url_mismatch"
            LOG.info("Sample %d/%d: %s", i, len(sample), entry["status"])
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = repr(exc)
            LOG.exception("Failed to fetch sample row %d", i)
        manifest.append(entry)

    write_json(records_dir / "manifest.json", {
        "crawl_name": crawl_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_sample_size": sample_size,
        "fetched_count": sum(x["status"].startswith("fetched") for x in manifest),
        "entries": manifest,
    })
    LOG.info("Stage 1 collection finished. Manifest: %s", records_dir / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: collect the Rwandan Common Crawl index.")
    parser.add_argument("--index", required=True, help="Local Parquet file or directory containing Parquet files.")
    parser.add_argument("--output", default="data/bronze", help="Bronze output directory.")
    parser.add_argument("--crawl-name", required=True, help="Common Crawl crawl identifier, e.g. CC-MAIN-2026-47.")
    parser.add_argument("--sample-size", type=int, default=20, help="Number of WARC records to fetch (default: 20).")
    parser.add_argument("--seed", type=int, default=42, help="Random sample seed.")
    parser.add_argument("--base", default=DEFAULT_BASE, help="Common Crawl data host base URL.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_collection(
        index_path=Path(args.index),
        output_dir=Path(args.output),
        crawl_name=args.crawl_name,
        sample_size=args.sample_size,
        seed=args.seed,
        base=args.base,
    )


if __name__ == "__main__":
    main()
