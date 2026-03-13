from pathlib import Path
import boto3
import logging
import os
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# Logging
# --------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --------------------------------------------------
# Configuration MinIO
# --------------------------------------------------
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
BUCKET_NAME = "otu-datalake"

BASE_DATA_PATH = Path("Data")

METADATA_FILE = BASE_DATA_PATH / "metadata.txt"

OTU_FILES = [
    {
        "filename": "OTUtable_bactV3V4_filtered.txt",
        "domain": "bacteria",
        "marker": "V3V4",
    },
    {
        "filename": "OTUtable_euksV1V2.txt",
        "domain": "eukaryota",
        "marker": "V1V2",
    },
    {
        "filename": "OTUtable_euksV4.txt",
        "domain": "eukaryota",
        "marker": "V4",
    },
    {
        "filename": "OTUtable_euksV9.txt",
        "domain": "eukaryota",
        "marker": "V9",
    },
    {
        "filename": "OTUtable_foram37F.txt",
        "domain": "foraminifera",
        "marker": "37F",
    },
]

# --------------------------------------------------
# S3 client (MinIO)
# --------------------------------------------------
s3 = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY,
)

# --------------------------------------------------
# Functions
# --------------------------------------------------
def ensure_bucket_exists():
    """Vérifie si le bucket existe, sinon le crée."""
    try:
        s3.head_bucket(Bucket=BUCKET_NAME)
        logging.info(f"Bucket '{BUCKET_NAME}' exists.")
    except ClientError:
        logging.info(f"Bucket '{BUCKET_NAME}' not found. Creating...")
        s3.create_bucket(Bucket=BUCKET_NAME)
        logging.info(f"Bucket '{BUCKET_NAME}' created.")

def upload_file(local_path: Path, s3_key: str):
    if not local_path.exists():
        raise FileNotFoundError(f"File not found: {local_path}")

    logging.info(f"Uploading {local_path} → s3://{BUCKET_NAME}/{s3_key}")
    s3.upload_file(
        Filename=str(local_path),
        Bucket=BUCKET_NAME,
        Key=s3_key,
    )

def ingest_metadata():
    upload_file(
        METADATA_FILE,
        "raw/metadata/metadata.txt"
    )

def ingest_otus():
    for otu in OTU_FILES:
        local_path = BASE_DATA_PATH / otu["filename"]
        s3_key = (
            f"raw/otus/"
            f"domain={otu['domain']}/"
            f"marker={otu['marker']}/"
            f"{otu['filename']}"
        )
        upload_file(local_path, s3_key)

# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    logging.info("Starting RAW ingestion to MinIO")

    ensure_bucket_exists()
    ingest_metadata()
    ingest_otus()

    logging.info("RAW ingestion to MinIO completed successfully")

