from pyspark.sql import SparkSession
from pyspark.sql.functions import col, broadcast
import os
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")

spark = (
    SparkSession.builder
    .appName("Join OTU and Metadata - Usage layer")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.4.1")
    .config("spark.hadoop.fs.s3a.endpoint", S3_ENDPOINT)
    .config("spark.hadoop.fs.s3a.access.key", MINIO_ACCESS_KEY)
    .config("spark.hadoop.fs.s3a.secret.key", MINIO_SECRET_KEY)
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .getOrCreate()
)

BUCKET = "otu-datalake"
OTU_PATH = f"s3a://{BUCKET}/formatted/otus_long/"
METADATA_PATH = f"s3a://{BUCKET}/formatted/metadata/metadata.parquet"
OUT_PATH = f"s3a://{BUCKET}/usage/otu_metadata/"

otu_df = spark.read.parquet(OTU_PATH).filter(col("abundance") > 0)
metadata_df = spark.read.parquet(METADATA_PATH)

logging.info("OTU distinct samples : %d", otu_df.select("sample_id").distinct().count())
logging.info("Metadata distinct samples: %d", metadata_df.select("sample_id").distinct().count())

joined_df = (
    otu_df
    .join(
        broadcast(metadata_df),
        on="sample_id",
        how="inner"
    )
    .repartition(500)
)

(
    joined_df
    .write
    .mode("overwrite")
    .partitionBy("domain", "marker")
    .parquet(OUT_PATH)
)

spark.stop()
