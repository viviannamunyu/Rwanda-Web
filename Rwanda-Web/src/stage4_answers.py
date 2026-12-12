
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path


# ==================================================
# 1. SETTINGS
# ==================================================

PAGES_PATH = "data/processed/pages_tidy"
PAGERANK_PATH = "data/processed/pagerank_domains"
OUTPUT_DIR = "outputs/stage4"


# ==================================================
# 2. START SPARK
# ==================================================

spark = (
    SparkSession.builder
    .appName("RwandaWebStage4")
    .getOrCreate()
)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. LOAD STAGE 3 DATASETS
# ==================================================

pages = spark.read.parquet(PAGES_PATH)
pagerank = spark.read.parquet(PAGERANK_PATH)

# Keep successfully scraped pages only
pages = pages.filter(
    F.lower(F.trim(F.col("scrape_status"))) == "success"
)

# Standardise domain names
pages = pages.withColumn(
    "domain",
    F.lower(F.trim(F.col("domain")))
)

print("\nSuccessfully scraped pages:")
print(pages.count())


# ==================================================
# 4. INSPECT DETECTED LANGUAGE INFORMATION
# ==================================================

print("\nDetected language values:")

pages.groupBy("detected_languages") \
    .count() \
    .orderBy(F.desc("count")) \
    .show(20, truncate=False)


# ==================================================
# 5. CLASSIFY DOMAINS
# ==================================================

pages = pages.withColumn(
    "category",
    F.when(
        F.col("domain").rlike(r"(^|\.)gov\.rw$"),
        "Government"
    )
    .when(
        F.col("domain").rlike(r"(^|\.)ac\.rw$"),
        "Education"
    )
    .when(
        F.col("domain").rlike(r"(^|\.)co\.rw$"),
        "Business"
    )
    .otherwise("Rest")
)


# ==================================================
# 6. NORMALISE DECLARED LANGUAGES
# ==================================================

pages = pages.withColumn(
    "language",
    F.when(
        F.lower(F.trim(F.col("declared_language")))
        .rlike(r"^(rw|kin)(-|$)"),
        "Kinyarwanda"
    )
    .when(
        F.lower(F.trim(F.col("declared_language")))
        .rlike(r"^en(-|$)"),
        "English"
    )
    .when(
        F.lower(F.trim(F.col("declared_language")))
        .rlike(r"^fr(-|$)"),
        "French"
    )
    .when(
        F.lower(F.trim(F.col("declared_language")))
        .rlike(r"^sw(-|$)"),
        "Swahili"
    )
    .otherwise("Unknown")
)


# ==================================================
# QUESTION 1: SIZE AND DISTRIBUTION
# ==================================================

print("\n" + "=" * 65)
print("QUESTION 1: SIZE AND DISTRIBUTION OF THE RWANDAN WEB")
print("=" * 65)

total_pages = pages.count()

total_domains = pages.select(
    "domain"
).distinct().count()

q1 = (
    pages
    .groupBy("category")
    .agg(
        F.count("*").alias("page_count"),
        F.countDistinct("domain").alias("domain_count")
    )
)

# Calculate total pages and domains
totals = q1.agg(
    F.sum("page_count").alias("total_pages"),
    F.sum("domain_count").alias("total_domains")
).first()

# Calculate percentages
q1 = (
    q1
    .withColumn(
        "page_share_percent",
        F.round(
            F.col("page_count") /
            F.lit(totals["total_pages"]) * 100,
            2
        )
    )
    .withColumn(
        "domain_share_percent",
        F.round(
            F.col("domain_count") /
            F.lit(totals["total_domains"]) * 100,
            2
        )
    )
    .orderBy("category")
)

print(f"Total pages: {total_pages}")
print(f"Total unique domains: {total_domains}")

print("\nDistribution by category:")
q1.show(truncate=False)

q1.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv(f"{OUTPUT_DIR}/question1_distribution")


# ==================================================
# QUESTION 2: KINYARWANDA DISTRIBUTION
# ==================================================

print("\n" + "=" * 65)
print("QUESTION 2: KINYARWANDA BY WEBSITE CATEGORY")
print("=" * 65)

q2 = (
    pages
    .groupBy("category")
    .agg(
        F.count("*").alias("total_pages"),

        F.sum(
            F.when(
                F.col("language") == "Kinyarwanda", 1
            ).otherwise(0)
        ).alias("kinyarwanda_pages"),

        F.sum(
            F.when(
                F.col("language") != "Unknown", 1
            ).otherwise(0)
        ).alias("pages_with_declared_language"),

        F.sum(
            F.when(
                F.col("language") == "Unknown", 1
            ).otherwise(0)
        ).alias("unknown_language_pages"),

        F.countDistinct(
            F.when(
                F.col("language") == "Kinyarwanda",
                F.col("domain")
            )
        ).alias("domains_with_kinyarwanda_pages")
    )
    .withColumn(
        "kinyarwanda_share_all_pages_percent",
        F.round(
            F.col("kinyarwanda_pages") /
            F.col("total_pages") * 100,
            2
        )
    )
    .withColumn(
        "kinyarwanda_share_known_language_percent",
        F.when(
            F.col("pages_with_declared_language") > 0,
            F.round(
                F.col("kinyarwanda_pages") /
                F.col("pages_with_declared_language") * 100,
                2
            )
        ).otherwise(0)
    )
    .orderBy("category")
)

print("\nKinyarwanda distribution:")
q2.show(truncate=False)

q2.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv(f"{OUTPUT_DIR}/question2_kinyarwanda")


# ==================================================
# QUESTION 3: PAGERANK
# ==================================================

print("\n" + "=" * 65)
print("QUESTION 3: HIGHEST PAGERANK DOMAINS")
print("=" * 65)

q3 = (
    pagerank
    .select(
        F.col("node").alias("domain"),
        "rank",
        "rank_position"
    )
    .orderBy(F.asc("rank_position"))
)

print("\nTop 10 domains by PageRank:")
q3.show(10, truncate=False)

q3.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv(f"{OUTPUT_DIR}/question3_pagerank")


# ==================================================
# 7. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 65)
print("STAGE 4 COMPLETED")
print("=" * 65)

print(f"Pages analysed: {total_pages}")
print(f"Unique domains analysed: {total_domains}")
print(f"PageRank domains: {pagerank.count()}")
print(f"Results saved in: {OUTPUT_DIR}")

spark.stop()
