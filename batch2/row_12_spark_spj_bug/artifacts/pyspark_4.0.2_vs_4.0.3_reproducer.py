# FILE: artifacts/pyspark_4.0.2_vs_4.0.3_reproducer.py
# Verbatim PySpark 4.0.2 (buggy, SPARK-54378) vs 4.0.3 (SPARK-55848) reproducer.
# Requires a JVM Spark session — printed/saved as a reference; not executed here.
#
# Talk: Naveen Kumar Puppala, PyData Global 2026
# Original report : https://issues.apache.org/jira/browse/SPARK-54378
#                +  https://github.com/apache/spark/issues/54378
# Fix            : https://issues.apache.org/jira/browse/SPARK-55848
#                  PRs #54679 (master), #54749/#54751 (branch-4.1),
#                      #54851/#54852 (branch-4.0), #54875 (branch-3.5)
# Affected       : Spark 3.5.0–3.5.8, 4.0.2  (also 3.4.4 / 4.1.1 per JIRA)
# Fixed in       : Spark 3.5.9, 4.0.3, 4.1.2, master (4.2.0)
# Vendors        : NVIDIA RAPIDS (cudf-spark) marked P0; Stackable shipped the patch.

from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("SPARK-54378-SPJ-partial-clustering-repro")
    # --- the two configs from the talk that force a storage-partitioned join ---
    .config("spark.sql.autoBroadcastJoinThreshold", "-1")
    .config(
        "spark.sql.sources.v2.bucketing.partiallyClusteredDistribution.enabled",
        "true",
    )
    # --- additional V2 / Iceberg knobs required for SPJ to actually fire ---
    .config("spark.sql.sources.v2.bucketing.enabled", "true")
    .config("spark.sql.sources.v2.bucketing.pushPartValues.enabled", "true")
    .config("spark.sql.iceberg.planning.preserve-data-grouping", "true")
    .config("spark.sql.requireAllClusterKeysForCoPartition", "false")
    .getOrCreate()
)

# Two Iceberg tables, bucket(2, order_id) + identity(order_id).
# Seed order_id = 123 across ~20 data files so the planner splits it into 6 tasks.
df = spark.sql(
    """
    SELECT DISTINCT o.order_id
    FROM iceberg_catalog.db.orders o
    JOIN iceberg_catalog.db.order_items i
      ON o.order_id = i.order_id
    """
)
n = df.count()
# Spark 4.0.2 / 3.5.0–3.5.8  ->  505   silent wrong; job succeeded, no log
# Spark 4.0.3 / 3.5.9 / 4.1.2 ->  500   EnsureRequirements inserts Exchange
print("distinct order_id =", n)
