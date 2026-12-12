
"""
Stage 5: TF-IDF Search Engine for the Rwandan Web.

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
from pyspark.sql import functions as F
from pyspark.ml.feature import RegexTokenizer, HashingTF, IDF


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PAGES_PATH = "data/processed/pages_tidy"
DUPLICATES_PATH = "data/processed/minhash_duplicate_pairs"

NUM_FEATURES = 1 << 18

# Cached search index
_INDEX = None


# --------------------------------------------------
# 1. BUILD TF-IDF INDEX
# --------------------------------------------------

def build_index(spark):
    """
    Build a TF-IDF index from successfully scraped pages.
    """

    print("\nLoading cleaned web pages...")

    pages = (
        spark.read.parquet(PAGES_PATH)
        .filter(F.col("scrape_status") == "success")
        .fillna(
            "",
            subset=["title", "text", "address", "domain"]
        )
        .filter(F.col("address") != "")
    )

    # Give title words extra importance by repeating the title.
    pages = pages.withColumn(
        "content",
        F.concat_ws(
            " ",
            F.col("title"),
            F.col("title"),
            F.col("text")
        )
    )

    total_pages = pages.count()

    print("Successfully scraped pages:", total_pages)

    if total_pages == 0:
        raise ValueError("No successfully scraped pages found.")

    # Tokenization
    tokenizer = RegexTokenizer(
        inputCol="content",
        outputCol="words",
        pattern="\\W+",
        toLowercase=True,
        minTokenLength=1
    )

    tokenized = tokenizer.transform(pages)

    # Term frequency using feature hashing
    hashing = HashingTF(
        inputCol="words",
        outputCol="raw_features",
        numFeatures=NUM_FEATURES
    )

    featured = hashing.transform(tokenized)

    # Inverse document frequency
    idf = IDF(
        inputCol="raw_features",
        outputCol="features"
    )

    idf_model = idf.fit(featured)

    indexed = idf_model.transform(featured)

    # --------------------------------------------------
    # 2. BUILD NEAR-DUPLICATE GROUPS
    # --------------------------------------------------

    print("\nLoading near-duplicate pairs...")

    try:
        duplicate_pairs = (
            spark.read.parquet(DUPLICATES_PATH)
            .select("page_a", "page_b")
            .dropna()
            .collect()
        )

    except Exception as error:
        print("Warning: Could not load duplicate pairs:", error)
        duplicate_pairs = []

    # Union-Find data structure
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

    # Collect the indexed documents.
    rows = indexed.select(
        "address",
        "domain",
        "title",
        "text",
        "features"
    ).collect()

    documents = []

    page_addresses = {
        row["address"] for row in rows
    }

    matched_pairs = 0

    # Connect pages belonging to the same duplicate group.
    for pair in duplicate_pairs:

        page_a = pair["page_a"]
        page_b = pair["page_b"]

        # Confirm that identifiers match page addresses.
        if page_a in page_addresses and page_b in page_addresses:
            union(page_a, page_b)
            matched_pairs += 1

    # Prepare local search documents.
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

    print("\nTF-IDF index successfully created.")
    print("Indexed documents:", len(documents))
    print("Duplicate pairs loaded:", len(duplicate_pairs))
    print("Duplicate pairs matched:", matched_pairs)

    if duplicate_pairs and matched_pairs == 0:
        print(
            "WARNING: Duplicate identifiers do not match "
            "page addresses. Check the MinHash output."
        )

    return {
        "tokenizer": tokenizer,
        "hashing": hashing,
        "idf_model": idf_model,
        "documents": documents,
        "spark": spark
    }


# --------------------------------------------------
# 3. CREATE SEARCH SNIPPETS
# --------------------------------------------------

def make_snippet(text, query, length=240):
    """
    Extract a short text preview around a query term.
    """

    if not text:
        return ""

    words = re.findall(r"\w+", query.lower())

    lower_text = text.lower()

    position = -1

    for word in words:

        position = lower_text.find(word)

        if position >= 0:
            break

    if position >= 0:
        start = max(0, position - 80)
    else:
        start = 0

    snippet = text[start:start + length].strip()

    if start > 0:
        snippet = "..." + snippet

    if start + length < len(text):
        snippet += "..."

    return snippet


# --------------------------------------------------
# 4. CALCULATE COSINE SIMILARITY
# --------------------------------------------------

def cosine_similarity(query_vector, document_vector):
    """
    Calculate cosine similarity between two TF-IDF vectors.
    """

    query_norm = sqrt(query_vector.dot(query_vector))
    document_norm = sqrt(document_vector.dot(document_vector))

    if query_norm == 0 or document_norm == 0:
        return 0.0

    similarity = query_vector.dot(document_vector) / (
        query_norm * document_norm
    )

    return float(similarity)


# --------------------------------------------------
# 5. SEARCH THE RWANDAN WEB
# --------------------------------------------------

def search(query, k=10):
    """
    Search indexed web pages.

    Returns up to k results ranked by cosine similarity.

    Each result contains:
    - title
    - address
    - domain
    - snippet
    - score
    """

    global _INDEX

    if not query or not query.strip():
        return []

    if k <= 0:
        return []

    # Build index only once.
    if _INDEX is None:

        spark = (
            SparkSession.builder
            .appName("RwandaWebSearch")
            .config("spark.sql.shuffle.partitions", "8")
            .getOrCreate()
        )

        _INDEX = build_index(spark)

    index = _INDEX

    # Transform the query using the same tokenizer.
    query_df = index["spark"].createDataFrame(
        [(query,)],
        ["content"]
    )

    query_df = index["tokenizer"].transform(query_df)

    # Convert query words into feature vectors.
    query_df = index["hashing"].transform(query_df)

    # Apply the trained IDF model.
    query_df = index["idf_model"].transform(query_df)

    query_vector = (
        query_df.select("features").first()["features"]
    )

    # Return no results if the query has no useful features.
    if query_vector.numNonzeros() == 0:
        return []

    results = []

    # Compare query against every indexed document.
    for document in index["documents"]:

        score = cosine_similarity(
            query_vector,
            document["features"]
        )

        if score > 0:

            results.append({
                "title": document["title"],
                "address": document["address"],
                "domain": document["domain"],
                "snippet": make_snippet(
                    document["text"],
                    query
                ),
                "score": score,
                "group": document["group"]
            })

    # Rank results from highest to lowest similarity.
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Remove near-duplicate results.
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


# --------------------------------------------------
# 6. COMMAND-LINE SEARCH INTERFACE
# --------------------------------------------------

def main():

    print("\n==========================================")
    print("       RWANDAN WEB SEARCH ENGINE")
    print("==========================================")

    print("Search the indexed Rwandan web.")
    print("Type 'exit' to stop.")

    while True:

        query = input("\nSearch query: ").strip()

        if query.lower() == "exit":
            break

        try:
            results = search(query, k=10)

            if not results:
                print("\nNo matching results found.")
                continue

            print(f"\nFound {len(results)} results.")

            for i, result in enumerate(results, start=1):

                print(f"\n{i}. {result['title']}")

                print("URL:", result["address"])

                print("Domain:", result["domain"])

                print(
                    "Relevance:",
                    round(result["score"], 4)
                )

                print("Snippet:", result["snippet"])

        except Exception as error:
            print("\nSearch error:", error)

    print("\nSearch session finished.")


if __name__ == "__main__":
    main()
