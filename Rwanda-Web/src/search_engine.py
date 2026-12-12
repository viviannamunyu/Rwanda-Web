"""Stage 5: TF-IDF search engine. To be implemented."""

"""
Stage 5: TF-IDF search engine for the Rwandan web.

Uses Spark ML:
- RegexTokenizer
- HashingTF
- IDF

Search results are ranked using cosine similarity.
Near-duplicate pages are grouped so only one appears in results.
"""

import re
from math import sqrt

from pyspark.sql import SparkSession
from pyspark.ml.feature import RegexTokenizer, HashingTF, IDF


PAGES_PATH = "data/processed/pages_tidy"
DUPLICATES_PATH = "data/processed/minhash_duplicate_pairs"

NUM_FEATURES = 1 << 18

# Cached search index
_INDEX = None


def build_index(spark):
    """Build the TF-IDF index from all successfully scraped pages."""

    print("\nLoading pages...")

    pages = (
        spark.read.parquet(PAGES_PATH)
        .filter("scrape_status = 'success'")
        .fillna("", subset=["title", "text", "address", "domain"])
        .filter("address != ''")
    )

    # Repeat title to give title words extra weight.
    pages = pages.withColumn(
        "content",
        pages.title + " " + pages.title + " " + pages.text
    )

    print("Number of pages:", pages.count())

    # Step 1: Tokenization
    tokenizer = RegexTokenizer(
        inputCol="content",
        outputCol="words",
        pattern="\\W+",
        toLowercase=True,
        minTokenLength=1
    )

    tokenized = tokenizer.transform(pages)

    # Step 2: Convert words into numerical feature vectors.
    hashing = HashingTF(
        inputCol="words",
        outputCol="raw_features",
        numFeatures=NUM_FEATURES
    )

    featured = hashing.transform(tokenized)

    # Step 3: Calculate inverse document frequency.
    idf = IDF(
        inputCol="raw_features",
        outputCol="features"
    )

    idf_model = idf.fit(featured)
    indexed = idf_model.transform(featured)

    # Step 4: Read near-duplicate pairs.
    duplicate_pairs = []

    try:
        duplicate_pairs = (
            spark.read.parquet(DUPLICATES_PATH)
            .select("page_a", "page_b")
            .collect()
        )
    except Exception as e:
        print("Warning: Could not load duplicate pairs:", e)

    # Step 5: Build duplicate groups using Union-Find.
    parent = {}

    def find(x):
        parent.setdefault(x, x)

        if parent[x] != x:
            parent[x] = find(parent[x])

        return parent[x]

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for pair in duplicate_pairs:
        union(pair["page_a"], pair["page_b"])

    # Step 6: Collect indexed documents locally.
    documents = []

    rows = indexed.select(
        "address", "domain", "title", "text", "features"
    ).collect()

    for row in rows:
        address = row["address"]

        documents.append({
            "address": address,
            "domain": row["domain"],
            "title": row["title"],
            "text": row["text"],
            "features": row["features"],
            "group": find(address)
        })

    print("TF-IDF index created successfully.")
    print("Indexed documents:", len(documents))
    print("Near-duplicate pairs:", len(duplicate_pairs))

    return {
        "tokenizer": tokenizer,
        "hashing": hashing,
        "idf_model": idf_model,
        "documents": documents
    }


def make_snippet(text, query, length=240):
    """Create a short snippet around a query word."""

    if not text:
        return ""

    words = re.findall(r"\w+", query.lower())
    lower_text = text.lower()

    position = -1

    for word in words:
        position = lower_text.find(word)

        if position >= 0:
            break

    start = max(0, position - 80) if position >= 0 else 0

    snippet = text[start:start + length].strip()

    if start > 0:
        snippet = "..." + snippet

    if start + length < len(text):
        snippet += "..."

    return snippet


def search(query, k=10):
    """
    Search the indexed pages.

    Returns up to k results containing:
    title, address, domain, snippet and relevance score.
    """

    global _INDEX

    if not query or not query.strip():
        return []

    if k <= 0:
        return []

    # Build the index only once.
    if _INDEX is None:

        spark = (
            SparkSession.builder
            .appName("RwandaWebSearch")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )

        _INDEX = build_index(spark)

    index = _INDEX

    # Step 1: Transform the search query.
    query_df = index["tokenizer"].transform(
        index["documents"] and
        index["query_schema"].createDataFrame([(query,)])
    ) if "query_schema" in index else None

    # Create a one-row DataFrame for the query.
    if query_df is None:
        spark = SparkSession.getActiveSession()

        query_df = spark.createDataFrame(
            [(query,)],
            ["content"]
        )

        query_df = index["tokenizer"].transform(query_df)

    # Step 2: Hash query words.
    query_df = index["hashing"].transform(query_df)

    # Step 3: Apply the same IDF model used for documents.
    query_df = index["idf_model"].transform(query_df)

    query_row = query_df.select("features").first()
    query_vector = query_row["features"]

    query_norm = sqrt(query_vector.dot(query_vector))

    if query_norm == 0:
        return []

    results = []

    # Step 4: Calculate cosine similarity.
    for document in index["documents"]:

        doc_vector = document["features"]
        doc_norm = sqrt(doc_vector.dot(doc_vector))

        if doc_norm == 0:
            continue

        score = query_vector.dot(doc_vector) / (
            query_norm * doc_norm
        )

        if score > 0:
            results.append({
                "title": document["title"],
                "address": document["address"],
                "domain": document["domain"],
                "snippet": make_snippet(
                    document["text"], query
                ),
                "score": float(score),
                "group": document["group"]
            })

    # Step 5: Rank by relevance.
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Step 6: Remove near-duplicate results.
    unique_results = []
    seen_groups = set()

    for result in results:

        group = result["group"]

        if group not in seen_groups:

            seen_groups.add(group)

            unique_results.append(result)

        if len(unique_results) >= k:
            break

    # Remove internal duplicate-group identifiers.
    for result in unique_results:
        result.pop("group")

    return unique_results


def main():

    print("\n========== RWANDAN WEB SEARCH ENGINE ==========")
    print("Enter a query, or type 'exit' to stop.")

    while True:

        query = input("\nSearch query: ").strip()

        if query.lower() == "exit":
            break

        results = search(query, k=10)

        if not results:
            print("No matching results found.")
            continue

        for i, result in enumerate(results, start=1):

            print(f"\n{i}. {result['title']}")
            print("Address:", result["address"])
            print("Domain:", result["domain"])
            print("Relevance:", round(result["score"], 4))
            print("Snippet:", result["snippet"])

    print("\nSearch session finished.")


if __name__ == "__main__":
    main()
