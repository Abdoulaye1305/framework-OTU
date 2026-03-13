from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, expr
import os
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# Configuration
# --------------------------------------------------
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")

# --------------------------------------------------
# Spark session (MinIO / S3A)
# --------------------------------------------------
spark = (
    SparkSession.builder
    .appName("Format OTU tables")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.4.1")
    .config("spark.hadoop.fs.s3a.endpoint", S3_ENDPOINT)
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .config("spark.hadoop.fs.s3a.access.key", MINIO_ACCESS_KEY)
    .config("spark.hadoop.fs.s3a.secret.key", MINIO_SECRET_KEY)
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .getOrCreate()
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------
BUCKET = "otu-datalake"

RAW_BASE = f"s3a://{BUCKET}/raw/otus/"
OUT_BASE = f"s3a://{BUCKET}/formatted/otus_long/"

OTU_SOURCES = [
    {"domain": "bacteria", "marker": "V3V4", "file": "OTUtable_bactV3V4_filtered.txt"},
    {"domain": "eukaryota", "marker": "V1V2", "file": "OTUtable_euksV1V2.txt"},
    {"domain": "eukaryota", "marker": "V4", "file": "OTUtable_euksV4.txt"},
    {"domain": "eukaryota", "marker": "V9", "file": "OTUtable_euksV9.txt"},
    {"domain": "foraminifera", "marker": "37F", "file": "OTUtable_foram37F.txt"},
]

# --------------------------------------------------
# Processing
# --------------------------------------------------
for src in OTU_SOURCES:
    input_path = (
        f"{RAW_BASE}"
        f"domain={src['domain']}/"
        f"marker={src['marker']}/"
        f"{src['file']}"
    )

    print(f"Processing {input_path}")

    df = (
        spark.read
        .option("header", True)
        .option("sep", "\t")
        .csv(input_path)
    )

    # Identification des colonnes
    otu_col = df.columns[0]
    
    # Exclude metadata columns to identify sample columns
    metadata_cols = {otu_col, "Total_abund", "Total_Abund_Otu", "Taxa", "order_orig"}
    sample_cols = [c for c in df.columns if c not in metadata_cols]

    # Repartition to avoid OOM
    df = df.repartition(200)

    # Wide → Long (stack)
    stack_expr = ", ".join(
        [f"'{c}', `{c}`" for c in sample_cols]
    )

    long_df = (
        df
        .select(
            col(otu_col).alias("otu_id"),
            expr(f"stack({len(sample_cols)}, {stack_expr}) as (sample_id, abundance)")
        )
        .withColumn("abundance", col("abundance").cast("double"))
        .withColumn("domain", lit(src["domain"]))
        .withColumn("marker", lit(src["marker"]))
        .filter(col("abundance").isNotNull())
    )

    (
        long_df
        .write
        .mode("append")
        .partitionBy("domain", "marker")
        .parquet(OUT_BASE)
    )

spark.stop()
