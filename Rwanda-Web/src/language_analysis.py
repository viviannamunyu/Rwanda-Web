
"""
Stage 3.2: Language analysis
Compare declared and Common Crawl detected languages.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

INPUT_PATH = "data/processed/pages_tidy"
OUTPUT_PATH = "data/processed"


def normalise_language(column):
    value = F.lower(F.trim(column))

    return (
        F.when(value.rlike("^(rw|kin)(-|$)"), "Kinyarwanda")
        .when(value.rlike("^(en)(-|$)"), "English")
        .when(value.rlike("^(fr)(-|$)"), "French")
        .when(value.rlike("^(sw)(-|$)"), "Swahili")
        .otherwise("Other/Unknown")
    )


def analyse_language(pages, language_column, label):
    # Keep only records with language information.
    data = (
        pages
        .filter(F.col(language_column).isNotNull())
        .withColumn(
            "language",
            normalise_language(F.col(language_column))
        )
    )

    # Page shares by zone.
    page_stats = (
        data
        .groupBy("zone", "language")
        .agg(F.count("*").alias("page_count"))
        .withColumn(
            "page_share",
            F.col("page_count") /
            F.sum("page_count").over(Window.partitionBy("zone"))
        )
    )

    # Assign each domain its most frequent language.
    domain_counts = (
        data
        .groupBy("zone", "domain", "language")
        .agg(F.count("*").alias("pages_in_language"))
    )

    window = Window.partitionBy("zone", "domain").orderBy(
        F.desc("pages_in_language"),
        F.asc("language")
    )

    domain_language = (
        domain_counts
        .withColumn("rank", F.row_number().over(window))
        .filter(F.col("rank") == 1)
    )

    # Domain shares by zone.
    domain_stats = (
        domain_language
        .groupBy("zone", "language")
        .agg(F.countDistinct("domain").alias("domain_count"))
        .withColumn(
            "domain_share",
            F.col("domain_count") /
            F.sum("domain_count").over(Window.partitionBy("zone"))
        )
    )

    page_stats.write.mode("overwrite").parquet(
        f"{OUTPUT_PATH}/{label}_page_shares"
    )

    domain_stats.write.mode("overwrite").parquet(
        f"{OUTPUT_PATH}/{label}_domain_shares"
    )

    print(f"\n========== {label.upper()} PAGE SHARES ==========")
    page_stats.orderBy("zone", "language").show(100, truncate=False)

    print(f"\n========== {label.upper()} DOMAIN SHARES ==========")
    domain_stats.orderBy("zone", "language").show(100, truncate=False)

    return page_stats, domain_stats


def main():
    spark = (
        SparkSession.builder
        .appName("RwandaLanguageAnalysis")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    pages = spark.read.parquet(INPUT_PATH)

    # Declared language analysis.
    declared_pages, declared_domains = analyse_language(
        pages,
        "declared_language",
        "declared_language"
    )

    # Common Crawl detected language analysis.
    if (
        "detected_languages" in pages.columns
        and pages.filter(
            F.col("detected_languages").isNotNull()
        ).limit(1).count() > 0
    ):
        detected_pages, detected_domains = analyse_language(
            pages,
            "detected_languages",
            "detected_language"
        )

        print("\nDetected versus declared language analysis is available.")

    else:
        print(
            "\nWARNING: Common Crawl detected-language metadata "
            "is not available in the current Stage 2 dataset."
        )

    spark.stop()


if __name__ == "__main__":
    main()
