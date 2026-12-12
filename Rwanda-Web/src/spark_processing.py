
"""
Stage 3.1: Spark processing
Build one tidy table of Rwanda web pages.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType
from urllib.parse import urlparse
import re

INPUT_PATH = "data/silver/rwanda_pages"
OUTPUT_PATH = "data/processed/pages_tidy"


def create_spark_session():
    return (
        SparkSession.builder
        .appName("RwandaWebStage3")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def clean_domain(host):
    if not host:
        return None

    host = host.lower().strip()
    host = host.split(":")[0]

    if host.startswith("www."):
        host = host[4:]

    return host.rstrip(".")


def get_zone(domain):
    if not domain:
        return None

    parts = domain.split(".")
    return "." + parts[-1] if len(parts) > 1 else "unknown"


def build_tidy_table(spark):
    # Read all Stage 2 Parquet partitions.
    raw = spark.read.parquet(INPUT_PATH)

    # Keep successfully scraped pages with usable URLs.
    raw = raw.filter(
        (F.col("scrape_status") == "success") &
        F.col("url").isNotNull()
    )

    # Normalise domains.
    clean_domain_udf = F.udf(clean_domain, StringType())
    zone_udf = F.udf(get_zone, StringType())

    pages = (
        raw
        .withColumn("address", F.col("url"))
        .withColumn(
            "domain",
            clean_domain_udf(F.col("url_host_name"))
        )
        .withColumn(
            "zone",
            zone_udf(clean_domain_udf(F.col("url_host_name")))
        )
        .withColumn("text", F.coalesce(F.col("visible_text"), F.lit("")))
        .withColumn(
            "number_of_links",
            F.coalesce(
                F.col("outgoing_link_count"),
                F.size("outgoing_links"),
                F.lit(0)
            )
        )
    )

    # Detect whether Common Crawl language metadata exists.
    possible_language_columns = [
        "detected_languages",
        "common_crawl_detected_languages",
        "languages"
    ]

    available_language_column = next(
        (c for c in possible_language_columns if c in pages.columns),
        None
    )

    if available_language_column:
        pages = pages.withColumn(
            "detected_languages",
            F.col(available_language_column).cast("string")
        )
    else:
        pages = pages.withColumn(
            "detected_languages",
            F.lit(None).cast("string")
        )

    # Final tidy table.
    tidy = pages.select(
        "address",
        "domain",
        "zone",
        F.coalesce(F.col("title"), F.lit("")).alias("title"),
        "text",
        F.col("declared_lang").alias("declared_language"),
        "detected_languages",
        "number_of_links",
        "outgoing_domains",
        "text_chars",
        "scrape_status"
    ).filter(F.col("domain").isNotNull())

    return tidy


def main():
    spark = create_spark_session()

    pages = build_tidy_table(spark)

    print("\n========== TIDY TABLE SCHEMA ==========")
    pages.printSchema()

    print("\n========== PAGE COUNT ==========")
    print(pages.count())

    print("\n========== SAMPLE PAGES ==========")
    pages.show(5, truncate=80)

    # Save the tidy table.
    pages.write.mode("overwrite").parquet(OUTPUT_PATH)

    print("\nSaved tidy pages to:", OUTPUT_PATH)

    print("\n========== EXECUTION PLAN ==========")
    pages.explain(mode="formatted")

    spark.stop()


if __name__ == "__main__":
    main()
