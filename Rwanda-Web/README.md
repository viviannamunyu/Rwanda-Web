# The Rwandan Web — AIMS Big Data Analytics Project

This repository analyses the `.rw` portion of a shared Common Crawl URL index and builds a small search engine.

## Project stages

1. **Collect:** inspect the shared Parquet index, count pages/domains/zones, and fetch 20 WARC records.
2. **Scrape:** extract page titles, visible text, declared language, and outgoing links.
3. **Process at scale:** use Spark for language analysis, MinHash near-duplicates, and PageRank.
4. **Answer questions:** report the size, language mix, and central websites.
5. **Build a search engine:** TF-IDF search with snippets and duplicate handling.

## Setup

Create/activate your course environment, then install:

```bash
pip install -r requirements.txt
```

The starter collection code expects the shared `.rw` Parquet index to be available locally. Do not commit the crawl data to GitHub.

## Stage 1: Collection

From the repository root, run:

```bash
python -m src.common_crawl --index /path/to/shared_rw_index.parquet --output data/bronze --crawl-name CC-MAIN-2026-47 --sample-size 20
```

If the shared index is a directory containing multiple Parquet files, pass the directory path. The program reads the supplied local data; it does not query Common Crawl's index server.

The script writes:
- `data/bronze/index_summary.json`
- `data/bronze/zone_counts.csv`
- `data/bronze/sample_warc_records/` containing the 20 raw WARC response records and a manifest.

Review `python -m src.common_crawl --help` for options.

## Important

- Confirm the actual crawl name and index path before running.
- The script fetches one WARC record at a time and waits at least one second between requests.
- It uses the supplied starter-code approach: HTTP Range requests against `data.commoncrawl.org`.
- Keep raw records unchanged. The script saves the original WARC response bytes returned by the archive iterator.
- Record any unavailable or failed records in the manifest; do not silently count them as successful.

## Repository layout

- `src/`: reusable project code.
- `notebooks/`: stage notebooks.
- `data/`: bronze, silver, and processed data (data itself stays out of Git).
- `outputs/`: figures and tables.
- `report.pdf`: final report, to be generated after analysis.
