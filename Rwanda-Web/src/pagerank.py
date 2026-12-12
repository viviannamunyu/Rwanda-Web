
"""
Stage 3.4: Domain graph and PageRank using Spark.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType
from pyspark.sql.window import Window


INPUT_PATH = "data/processed/pages_tidy"
OUTPUT_PATH = "data/processed"


def clean_domain(domain):
    if not domain:
        return None

    domain = domain.lower().strip()

    if domain.startswith("www."):
        domain = domain[4:]

    return domain.rstrip(".")


def main():
    spark = (
        SparkSession.builder
        .appName("RwandaWebPageRank")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    domain_udf = F.udf(clean_domain, StringType())

    pages = spark.read.parquet(INPUT_PATH)

    # Create the set of website nodes.
    nodes = (
        pages
        .select("domain")
        .distinct()
        .filter(F.col("domain").isNotNull())
        .withColumnRenamed("domain", "node")
    )

    # Convert outgoing links into domain-to-domain edges.
    edges = (
        pages
        .select(
            F.col("domain").alias("source"),
            F.explode_outer("outgoing_domains").alias("destination")
        )
        .withColumn(
            "destination",
            domain_udf(F.col("destination"))
        )
        .filter(
            F.col("source").isNotNull() &
            F.col("destination").isNotNull()
        )
        .dropDuplicates(["source", "destination"])
    )

    # Keep links between domains in our crawled dataset.
    edges = (
        edges
        .join(
            nodes.withColumnRenamed("node", "target"),
            F.col("destination") == F.col("target"),
            "inner"
        )
        .select("source", "destination")
        .dropDuplicates()
    )

    # Save graph edges.
    edges.write.mode("overwrite").parquet(
        f"{OUTPUT_PATH}/domain_edges"
    )

    print("\n========== GRAPH SUMMARY ==========")
    print("Number of nodes:", nodes.count())
    print("Number of edges:", edges.count())

    # Calculate outgoing degree.
    out_degree = (
        edges
        .groupBy("source")
        .agg(F.countDistinct("destination").alias("out_degree"))
    )

    # Initialise PageRank.
    number_of_nodes = nodes.count()

    if number_of_nodes == 0:
        print("No domains found.")
        spark.stop()
        return

    ranks = nodes.withColumn(
        "rank",
        F.lit(1.0 / number_of_nodes)
    )

    damping = 0.85
    iterations = 20

    # Identify nodes with no outgoing links.
    outgoing_nodes = out_degree.select(
        F.col("source").alias("node")
    )

    dangling_nodes = nodes.join(
        outgoing_nodes,
        "node",
        "left_anti"
    )

    for iteration in range(iterations):

        # Calculate rank contribution from each source.
        contributions = (
            edges
            .join(
                ranks.withColumnRenamed("node", "source"),
                "source"
            )
            .join(out_degree, "source")
            .withColumn(
                "contribution",
                F.col("rank") / F.col("out_degree")
            )
            .groupBy("destination")
            .agg(
                F.sum("contribution").alias("incoming_rank")
            )
            .withColumnRenamed("destination", "node")
        )

        # Account for rank held by dangling nodes.
        dangling_rank = (
            ranks
            .join(dangling_nodes, "node")
            .agg(F.coalesce(F.sum("rank"), F.lit(0.0)))
            .first()[0]
        )

        dangling_contribution = (
            dangling_rank / number_of_nodes
        )

        # Update PageRank.
        ranks = (
            nodes
            .join(contributions, "node", "left")
            .fillna(0.0, subset=["incoming_rank"])
            .withColumn(
                "rank",
                F.lit((1 - damping) / number_of_nodes)
                + F.lit(damping) * (
                    F.col("incoming_rank")
                    + F.lit(dangling_contribution)
                )
            )
            .select("node", "rank")
        )

        print(f"Completed PageRank iteration {iteration + 1}")

    # Rank websites.
    window = Window.orderBy(F.desc("rank"))

    results = (
        ranks
        .withColumn("rank_position", F.row_number().over(window))
        .orderBy(F.desc("rank"))
    )

    print("\n========== TOP 20 DOMAINS ==========")
    results.show(20, truncate=False)

    results.write.mode("overwrite").parquet(
        f"{OUTPUT_PATH}/pagerank_domains"
    )

    print("\nPageRank results saved.")

    spark.stop()


if __name__ == "__main__":
    main()
