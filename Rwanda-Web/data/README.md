# Data instructions

Do not commit the Common Crawl index or WARC records to GitHub.

Place the instructor-provided `.rw` Parquet index somewhere accessible on your computer. Pass its file or directory path to `src.common_crawl`.

Stage 1 writes raw WARC response records under `data/bronze/`. Later stages will write extracted page data to `data/silver/` and analysis-ready data to `data/processed/`.

Record the crawl identifier (for example, `CC-MAIN-YYYY-NN`) and the source/location of the shared index in the project report.
