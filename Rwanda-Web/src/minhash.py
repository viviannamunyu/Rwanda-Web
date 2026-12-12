
"""
Stage 3.3: Near-duplicate detection using MinHash.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType
from pyspark.ml.feature import HashingTF, MinHashLSH
import re

INPUT_PATH = "data/processed/pages_tidy"
OUTPUT_PATH = "data/processed"


def create_shingles(text, k=3):
    """
    Convert text into word shingles.

    Example:
    ['the', 'rwanda', 'web', 'project']
    becomes:
    ['the rwanda web', 'rwanda web project']
    """

    if not text:
        return []

    words = re.findall(r"\b\w+\b", text.lower())

    if len(words) < k:
        return []

    return [
        " ".join(words[i:i + k])
        for i in range(len(words) - k + 1)
    ]


def main():
    spark = (
        SparkSession.builder
        .appName("RwandaMinHash")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    pages = spark.read.parquet(INPUT_PATH)

    # Keep pages with sufficient text.
    pages = pages.filter(F.length("text") >= 100)

    # Generate a unique identifier for each page in this run.
    pages = pages.withColumn(
        "page_id",
        F.monotonically_increasing_id()
    )

    shingle_udf = F.udf(
        create_shingles,
        ArrayType(StringType())
    )

    pages = pages.withColumn(
        "shingles",
        shingle_udf(F.col("text"))
    ).filter(F.size("shingles") > 0)

    # Convert shingles into binary feature vectors.
    hashing = HashingTF(
        inputCol="shingles",
        outputCol="features",
        numFeatures=1 << 18,
        binary=True
    )

    featured = hashing.transform(pages)

    # MinHash model.
    minhash = MinHashLSH(
        inputCol="features",
        outputCol="hashes",
        numHashTables=5,
        seed=42
    )

    model = minhash.fit(featured)

    # Find pairs with Jaccard distance <= 0.3.
    # This corresponds to similarity >= 0.7.
    pairs = model.approxSimilarityJoin(
        featured,
        featured,
        0.3,
        distCol="jaccard_distance"
    )

    duplicates = (
        pairs
        .filter(
            F.col("datasetA.page_id") <
            F.col("datasetB.page_id")
        )
        .select(
            F.col("datasetA.address").alias("page_a"),
            F.col("datasetB.address").alias("page_b"),
            F.col("datasetA.domain").alias("domain_a"),
            F.col("datasetB.domain").alias("domain_b"),
            F.col("jaccard_distance"),
            (1 - F.col("jaccard_distance")).alias("jaccard_similarity")
        )
        .dropDuplicates(["page_a", "page_b"])
    )

    print("\n========== NEAR-DUPLICATE PAIRS ==========")
    duplicates.orderBy("jaccard_distance").show(50, truncate=False)

    duplicates.write.mode("overwrite").parquet(
        f"{OUTPUT_PATH}/minhash_duplicate_pairs"
    )

    # Estimate the share of pages involved in detected duplicate pairs.
    total_pages = pages.select("page_id").distinct().count()

    duplicate_pages = (
        duplicates
        .select(F.col("page_a").alias("address"))
        .union(
            duplicates.select(F.col("page_b").alias("address"))
        )
        .distinct()
        .count()
    )

    repeated_share = (
        duplicate_pages / total_pages
        if total_pages > 0 else 0
    )

    print("\n========== DUPLICATE SUMMARY ==========")
    print("Total pages analysed:", total_pages)
    print("Near-duplicate pairs:", duplicates.count())
    print("Pages involved in near-duplicates:", duplicate_pages)
    print("Share of pages involved:", round(repeated_share * 100, 2), "%")

    spark.stop()


if __name__ == "__main__":
    main()
