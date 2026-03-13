import os
import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_replace, col
from pyspark.sql.types import IntegerType, DoubleType
from dotenv import load_dotenv

load_dotenv()

if "JAVA_HOME" not in os.environ:
    os.environ['JAVA_HOME'] = '/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home'

S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

spark = (
    SparkSession.builder
    .appName("Format Metadata")
    .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.4.1,com.amazonaws:aws-java-sdk-bundle:1.12.780")
    .config("spark.hadoop.fs.s3a.endpoint", S3_ENDPOINT)
    .config("spark.hadoop.fs.s3a.access.key", MINIO_ACCESS_KEY)
    .config("spark.hadoop.fs.s3a.secret.key", MINIO_SECRET_KEY)
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .getOrCreate()
)

raw_path = "s3a://otu-datalake/raw/metadata/metadata.txt"

logging.info(f"Reading RAW metadata from {raw_path}")

df_raw = (
    spark.read
    .option("header", True)
    .option("sep", "\t")
    .csv(raw_path)
)

logging.info("RAW metadata loaded")

df_formatted = (
    df_raw
    .withColumnRenamed("samples_names", "sample_id")
    .withColumnRenamed("Locality", "locality")
    .withColumnRenamed("Station", "station")
    .withColumnRenamed("Grab", "grab")
    .withColumnRenamed("Distance_cage_gps", "distance_cage_gps")
    .withColumnRenamed("Depth", "depth")
    .withColumnRenamed("pH", "ph")
    .withColumnRenamed("AMBI", "ambi")
    .withColumnRenamed("NSI", "nsi")
    .withColumnRenamed("ISI", "isi")
    .withColumnRenamed("NQI1", "nqi")
    .withColumn("col_plot", col("col_plot").cast(IntegerType()))
    .withColumn("station", col("station").cast(IntegerType()))
    .withColumn("grab", col("grab").cast(IntegerType()))
    .withColumn("distance_cage_gps", col("distance_cage_gps").cast(DoubleType()))
    .withColumn("depth", col("depth").cast(DoubleType()))
    .withColumn("ph", regexp_replace(col("ph"), ",", ".").cast(DoubleType()))
    .withColumn("ambi", regexp_replace(col("ambi"), ",", ".").cast(DoubleType()))
    .withColumn("nsi", regexp_replace(col("nsi"), ",", ".").cast(DoubleType()))
    .withColumn("isi", regexp_replace(col("isi"), ",", ".").cast(DoubleType()))
    .withColumn("nqi", regexp_replace(col("nqi"), ",", ".").cast(DoubleType()))
)

formatted_path = "s3a://otu-datalake/formatted/metadata/metadata.parquet"

logging.info(f"Writing formatted metadata to {formatted_path}")

(
    df_formatted
    .write
    .mode("overwrite")
    .parquet(formatted_path)
)

logging.info("Formatted metadata successfully written")

spark.stop()
