"""Stage 2: extract structured page information from Stage 1 Common Crawl HTML.

The script reads the Stage 1 manifest and the saved HTML response bodies. It does
not make live requests to websites. HTML is decoded as UTF-8 with errors='replace'.
For distributed processing, Spark mapPartitions reads and parses each HTML file.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

LOG = logging.getLogger("rwanda_web.stage2")


def normalise_url(url: str) -> str | None:
    """Return an absolute HTTP(S) URL without a fragment, or None."""
    if not url:
        return None
    url = url.strip()
    if not url:
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
            return None
        # Fragments identify locations within a page, not separate resources.
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", parts.query, ""))
    except ValueError:
        return None


def domain_from_url(url: str) -> str | None:
    """Extract a lowercase hostname, excluding a leading www."""
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
        if host.startswith("www."):
            host = host[4:]
        return host or None
    except ValueError:
        return None


def parse_html(raw_bytes: bytes, page_url: str) -> dict[str, Any]:
    """Extract required fields from one HTML response body."""
    decoded = raw_bytes.decode("utf-8", errors="replace")
    replacement_count = decoded.count("\ufffd")
    soup = BeautifulSoup(decoded, "html.parser")

    title = soup.title.get_text(" ", strip=True) if soup.title else None
    html_tag = soup.find("html")
    declared_lang = html_tag.get("lang") if html_tag else None
    if isinstance(declared_lang, list):
        declared_lang = " ".join(declared_lang)
    declared_lang = declared_lang.strip() if isinstance(declared_lang, str) else None
    if declared_lang == "":
        declared_lang = None

    # Remove elements that do not represent visible page text.
    for element in soup(["script", "style", "noscript", "template", "svg"]):
        element.decompose()
    body = soup.body if soup.body else soup
    visible_text = re.sub(r"\s+", " ", body.get_text(" ", strip=True)).strip()

    outgoing_links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        absolute = normalise_url(urljoin(page_url, str(anchor.get("href", ""))))
        if absolute:
            outgoing_links.add(absolute)

    sorted_links = sorted(outgoing_links)
    outgoing_domains = sorted({d for link in sorted_links if (d := domain_from_url(link))})

    return {
        "title": title,
        "visible_text": visible_text,
        "declared_lang": declared_lang,
        "outgoing_links": sorted_links,
        "outgoing_domains": outgoing_domains,
        "text_chars": len(visible_text),
        "outgoing_link_count": len(sorted_links),
        "outgoing_domain_count": len(outgoing_domains),
        "replacement_char_count": replacement_count,
        "had_decode_replacements": replacement_count > 0,
    }


def resolve_raw_file(raw_file: str, project_root: Path) -> Path:
    """Resolve a manifest raw_file path from common working-directory layouts."""
    candidate = Path(raw_file).expanduser()
    candidates = [candidate]
    if not candidate.is_absolute():
        candidates.extend([project_root / candidate, project_root.parent / candidate])
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Cannot find HTML file {raw_file!r}. Checked: " + ", ".join(str(p) for p in candidates)
    )


def load_manifest(manifest_path: Path, project_root: Path) -> list[dict[str, Any]]:
    """Load only successfully fetched records from a Stage 1 manifest."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = payload.get("entries", [])
    rows: list[dict[str, Any]] = []
    for entry in entries:
        if not str(entry.get("status", "")).startswith("fetched"):
            continue
        if not entry.get("raw_file") or not entry.get("url"):
            continue
        row = dict(entry)
        row["raw_file"] = str(resolve_raw_file(row["raw_file"], project_root))
        row["crawl_name"] = payload.get("crawl_name")
        rows.append(row)
    return rows


def scrape_local_record(entry: dict[str, Any]) -> dict[str, Any]:
    """Scrape one local HTML file and retain its Stage 1 metadata."""
    raw_path = Path(entry["raw_file"])
    raw_bytes = raw_path.read_bytes()
    extracted = parse_html(raw_bytes, entry["url"])
    result = {
        "crawl_name": entry.get("crawl_name"),
        "sample_number": int(entry.get("sample_number", 0)),
        "url": entry["url"],
        "url_host_name": entry.get("url_host_name"),
        "raw_file": str(raw_path),
        "raw_bytes": len(raw_bytes),
        "warc_target_uri": (entry.get("warc_metadata") or {}).get("warc_target_uri"),
        "url_matches_warc_target": entry.get("url_matches_warc_target"),
        "scrape_status": "success",
    }
    result.update(extracted)
    return result


def hand_test(records: list[dict[str, Any]], n: int = 30) -> list[dict[str, Any]]:
    """Run a small local test and print a compact quality summary."""
    if n < 1:
        raise ValueError("hand-test size must be at least 1")
    selected = records[:n]
    if len(selected) < n:
        LOG.warning(
            "Requested a hand-test of %d pages, but only %d successfully fetched pages exist. "
            "The test will use all available pages.", n, len(selected)
        )
    results: list[dict[str, Any]] = []
    for entry in selected:
        try:
            results.append(scrape_local_record(entry))
        except Exception as exc:
            results.append({
                "crawl_name": entry.get("crawl_name"),
                "sample_number": entry.get("sample_number"),
                "url": entry.get("url"),
                "scrape_status": "error",
                "error": repr(exc),
            })
    successful = [r for r in results if r.get("scrape_status") == "success"]
    print(f"Hand-test: {len(successful)}/{len(selected)} pages scraped successfully")
    print(f"Pages with non-empty titles: {sum(bool(r.get('title')) for r in successful)}")
    print(f"Pages with declared language: {sum(bool(r.get('declared_lang')) for r in successful)}")
    print(f"Pages with visible text: {sum(bool(r.get('visible_text')) for r in successful)}")
    print(f"Pages with decode replacement characters: {sum(r.get('had_decode_replacements', False) for r in successful)}")
    return results


# Spark worker function: top-level so it can be serialised by PySpark.
def scrape_partition(rows: Iterator[dict[str, Any]]) -> Iterator[tuple[Any, ...]]:
    """Parse one partition of manifest rows; return tuples matching SPARK_SCHEMA."""
    for entry in rows:
        try:
            record = scrape_local_record(entry)
            yield (
                record.get("crawl_name"), record.get("sample_number"), record.get("url"),
                record.get("url_host_name"), record.get("raw_file"), record.get("raw_bytes"),
                record.get("warc_target_uri"), record.get("url_matches_warc_target"),
                record.get("scrape_status"), record.get("title"), record.get("visible_text"),
                record.get("declared_lang"), record.get("outgoing_links", []),
                record.get("outgoing_domains", []), record.get("text_chars", 0),
                record.get("outgoing_link_count", 0), record.get("outgoing_domain_count", 0),
                record.get("replacement_char_count", 0), record.get("had_decode_replacements", False),
                None,
            )
        except Exception as exc:
            yield (
                entry.get("crawl_name"), int(entry.get("sample_number", 0)), entry.get("url"),
                entry.get("url_host_name"), entry.get("raw_file"), int(entry.get("raw_bytes", 0)),
                (entry.get("warc_metadata") or {}).get("warc_target_uri"),
                entry.get("url_matches_warc_target"), "error", None, None, None, [], [], 0, 0, 0, 0,
                False, repr(exc),
            )


def run_spark_scrape(
    manifest_path: Path,
    output_path: Path,
    project_root: Path,
    partitions: int = 4,
    app_name: str = "RwandaWeb-Stage2-Scraping",
) -> None:
    """Scrape manifest records with Spark mapPartitions and save silver Parquet."""
    from pyspark.sql import SparkSession
    from pyspark.sql.types import (
        ArrayType, BooleanType, IntegerType, LongType, StringType, StructField, StructType,
    )

    rows = load_manifest(manifest_path, project_root)
    if not rows:
        raise ValueError(f"No successfully fetched records found in {manifest_path}")

    schema = StructType([
        StructField("crawl_name", StringType(), True),
        StructField("sample_number", IntegerType(), False),
        StructField("url", StringType(), True),
        StructField("url_host_name", StringType(), True),
        StructField("raw_file", StringType(), True),
        StructField("raw_bytes", LongType(), True),
        StructField("warc_target_uri", StringType(), True),
        StructField("url_matches_warc_target", BooleanType(), True),
        StructField("scrape_status", StringType(), False),
        StructField("title", StringType(), True),
        StructField("visible_text", StringType(), True),
        StructField("declared_lang", StringType(), True),
        StructField("outgoing_links", ArrayType(StringType()), False),
        StructField("outgoing_domains", ArrayType(StringType()), False),
        StructField("text_chars", IntegerType(), False),
        StructField("outgoing_link_count", IntegerType(), False),
        StructField("outgoing_domain_count", IntegerType(), False),
        StructField("replacement_char_count", IntegerType(), False),
        StructField("had_decode_replacements", BooleanType(), False),
        StructField("scrape_error", StringType(), True),
    ])

    spark = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        rdd = spark.sparkContext.parallelize(rows, max(1, min(partitions, len(rows))))
        scraped_rdd = rdd.mapPartitions(scrape_partition)
        scraped_df = spark.createDataFrame(scraped_rdd, schema=schema)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scraped_df.write.mode("overwrite").parquet(str(output_path))

        # Display quality checks and retain these numbers in the terminal output.
        scraped_df.groupBy("scrape_status").count().show(truncate=False)
        scraped_df.selectExpr(
            "count(*) AS total_pages",
            "sum(CASE WHEN had_decode_replacements THEN 1 ELSE 0 END) AS pages_with_decode_replacements",
            "sum(replacement_char_count) AS total_replacement_characters",
            "sum(CASE WHEN title IS NULL OR title = '' THEN 1 ELSE 0 END) AS pages_without_title",
            "sum(CASE WHEN visible_text IS NULL OR visible_text = '' THEN 1 ELSE 0 END) AS pages_without_visible_text",
        ).show(truncate=False)
        print(f"Silver Parquet written to: {output_path.resolve()}")
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: scrape saved Common Crawl HTML into silver Parquet.")
    parser.add_argument("--manifest", required=True, help="Stage 1 manifest.json path.")
    parser.add_argument("--output", default="data/silver/rwanda_pages", help="Output Parquet directory.")
    parser.add_argument("--project-root", default=".", help="Project root used to resolve raw_file paths.")
    parser.add_argument("--partitions", type=int, default=4, help="Spark partitions.")
    parser.add_argument("--hand-test", type=int, default=30, help="Number of pages for the local hand-test before Spark (default: 30).")
    parser.add_argument("--skip-hand-test", action="store_true", help="Skip the local hand-test.")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    manifest_path = Path(args.manifest).expanduser().resolve()
    project_root = Path(args.project_root).expanduser().resolve()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = project_root / output_path

    rows = load_manifest(manifest_path, project_root)
    LOG.info("Found %d successfully fetched HTML records in the Stage 1 manifest.", len(rows))
    if not args.skip_hand_test:
        test_results = hand_test(rows, args.hand_test)
        # Write the manual test results separately for inspection.
        test_path = project_root / "outputs" / "tables" / "stage2_hand_test.json"
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(json.dumps(test_results, indent=2, ensure_ascii=False), encoding="utf-8")
        LOG.info("Hand-test details written to %s", test_path)

    run_spark_scrape(manifest_path, output_path, project_root, args.partitions)


if __name__ == "__main__":
    main()
