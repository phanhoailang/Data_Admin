# utils/storage.py
import os
from io import BytesIO
from dotenv import load_dotenv
from minio import Minio

load_dotenv()

ENDPOINT = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000")
ACCESS = os.getenv("MINIO_ACCESS_KEY", "admin")
SECRET = os.getenv("MINIO_SECRET_KEY", "admin123")
SECURE = os.getenv("MINIO_SECURE", "false").lower() in ("1", "true", "yes")
BUCKET = os.getenv("MINIO_BUCKET", "data")

minio_client = Minio(ENDPOINT, access_key=ACCESS, secret_key=SECRET, secure=SECURE)
if not minio_client.bucket_exists(BUCKET):
    minio_client.make_bucket(BUCKET)

def put_bytes(data: bytes, object_name: str, content_type: str = "application/octet-stream"):
    bio = BytesIO(data)
    minio_client.put_object(BUCKET, object_name, data=bio, length=len(data), content_type=content_type)
    return f"s3://{BUCKET}/{object_name}"

def put_text(text: str, object_name: str):
    return put_bytes(text.encode("utf-8"), object_name, "text/plain; charset=utf-8")
