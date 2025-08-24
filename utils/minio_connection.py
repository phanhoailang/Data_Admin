# utils/minio_connection.py
# -*- coding: utf-8 -*-
import os
from io import BytesIO
from typing import Optional, List
import logging

from minio import Minio
from minio.error import S3Error

# ──────────────────────────────────────────────────────────────────────────────
# Logging setup (tránh nhân đôi handler khi module được import nhiều lần)
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_BUCKET = os.getenv("MINIO_BUCKET", "data")  # bucket mặc định

class MinIOConnection:
    """Quản lý kết nối và thao tác với MinIO (S3-compatible)."""

    def __init__(
        self,
        endpoint: str = None,
        access_key: str = None,
        secret_key: str = None,
        secure: bool = False,
        bucket_name: Optional[str] = None,
    ):
        """
        Cho phép cấu hình qua ENV, nếu không thì dùng mặc định local.
        ENV hỗ trợ:
          - MINIO_ENDPOINT (vd: 127.0.0.1:9000)
          - MINIO_ACCESS_KEY
          - MINIO_SECRET_KEY
          - MINIO_SECURE  (true/false/1/0/yes/no)
          - MINIO_BUCKET
        """
        self.endpoint = endpoint or os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000")
        self.access_key = access_key or os.getenv("MINIO_ACCESS_KEY", "admin")
        self.secret_key = secret_key or os.getenv("MINIO_SECRET_KEY", "admin123")

        env_secure = os.getenv("MINIO_SECURE")
        if env_secure is not None:
            secure = str(env_secure).lower() in ("1", "true", "yes")
        self.secure = secure

        # Bucket mặc định dùng cho các thao tác nếu không truyền tham số
        self.bucket_name: str = bucket_name or os.getenv("MINIO_BUCKET", DEFAULT_BUCKET)

        self.client: Optional[Minio] = None

    # ─────────────────────────── Connection ───────────────────────────
    def connect(self) -> bool:
        """Tạo kết nối với MinIO server & kiểm tra bằng list_buckets()."""
        try:
            self.client = Minio(
                endpoint=self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure,
            )
            # gọi nhẹ để xác nhận kết nối
            _ = self.client.list_buckets()
            logger.info(f"✅ Kết nối MinIO OK: endpoint={self.endpoint}, secure={self.secure}")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi kết nối MinIO: {e}")
            self.client = None
            return False

    # ───────────────────────── Bucket helpers ─────────────────────────
    def ensure_bucket(self, bucket_name: Optional[str] = None) -> bool:
        """Đảm bảo bucket tồn tại (tạo nếu chưa có)."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            if not self.client.bucket_exists(bucket):
                self.client.make_bucket(bucket)
                logger.info(f"✅ Tạo bucket '{bucket}' thành công")
            else:
                logger.info(f"ℹ️ Bucket '{bucket}' đã tồn tại")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi ensure_bucket('{bucket}'): {e}")
            return False

    def create_bucket(self, bucket_name: Optional[str] = None) -> bool:
        """
        Alias cho ensure_bucket để tương thích với code cũ:
        minio_client.create_bucket(MINIO_BUCKET_NAME)
        """
        return self.ensure_bucket(bucket_name)

    # ─────────────────────────── Diagnostics ──────────────────────────
    def test_connection(self) -> bool:
        """List buckets để kiểm tra kết nối."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO. Vui lòng gọi connect() trước")
            return False
        try:
            buckets = self.client.list_buckets()
            print("\n" + "=" * 50)
            print("🗂️  DANH SÁCH BUCKETS TRONG MINIO")
            print("=" * 50)
            count = 0
            for b in buckets:
                count += 1
                print(f"📁 {b.name}  |  📅 {b.creation_date}")
            if count == 0:
                print("📭 Chưa có bucket nào")
            print("=" * 50)
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi test_connection: {e}")
            return False

    # ────────────────────────── List objects ──────────────────────────
    def list_objects(self, bucket_name: Optional[str] = None, prefix: str = "") -> List[str]:
        """Liệt kê objects trong bucket."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return []
        bucket = bucket_name or self.bucket_name
        try:
            objects = self.client.list_objects(bucket, prefix=prefix, recursive=True)
            names: List[str] = []
            print(f"\n📂 Objects trong bucket '{bucket}' (prefix='{prefix}'):")
            print("-" * 40)
            for obj in objects:
                print(f"📄 {obj.object_name} (Size: {obj.size} bytes)")
                names.append(obj.object_name)
            return names
        except Exception as e:
            logger.error(f"❌ Lỗi list_objects('{bucket}', prefix='{prefix}'): {e}")
            return []

    def list_common_prefixes(self, bucket_name: Optional[str] = None, prefix: str = "") -> List[str]:
        """
        List 'folders' (common prefixes). Thử delimiter trước, không được thì fallback.
        Lưu ý: một số phiên bản minio SDK không hỗ trợ 'delimiter' trong list_objects.
        """
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO.")
            return []
        bucket = bucket_name or self.bucket_name
        try:
            try:
                # Nếu SDK hỗ trợ delimiter (một số bản không có)
                it = self.client.list_objects(bucket, prefix=prefix, delimiter='/')  # type: ignore
                folders = []
                for obj in it:
                    if getattr(obj, "is_dir", False):
                        folders.append(obj.object_name)
                logger.info(f"✅ Folders (delimiter) tổng: {len(folders)}")
                return folders
            except TypeError as te:
                if "unexpected keyword argument 'delimiter'" in str(te):
                    logger.warning("⚠️ SDK không hỗ trợ 'delimiter'. Dùng fallback.")
                    found = set()
                    for obj in self.client.list_objects(bucket, prefix=prefix, recursive=True):
                        rel = obj.object_name[len(prefix):] if prefix else obj.object_name
                        if '/' in rel:
                            found.add((prefix or "") + rel.split('/', 1)[0] + '/')
                    folders = sorted(found)
                    logger.info(f"✅ Folders (fallback) tổng: {len(folders)}")
                    return folders
                raise
        except S3Error as e:
            logger.error(f"❌ Lỗi S3 list_common_prefixes: {e}")
            return []
        except Exception as e:
            logger.error(f"❌ Lỗi list_common_prefixes: {e}")
            return []

    # ───────────────────────── Upload helpers ─────────────────────────
    def upload_file(self, local_path: str, object_name: str,
                    bucket_name: Optional[str] = None,
                    content_type: Optional[str] = None) -> bool:
        """Upload file từ đường dẫn local lên MinIO."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            # đảm bảo bucket có sẵn
            if not self.ensure_bucket(bucket):
                return False
            self.client.fput_object(bucket, object_name, local_path, content_type=content_type)
            logger.info(f"✅ Uploaded '{local_path}' → s3://{bucket}/{object_name}")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi upload_file('{local_path}', '{object_name}'): {e}")
            return False

    def put_bytes(self, data: bytes, object_name: str,
                  content_type: str = "application/octet-stream",
                  bucket_name: Optional[str] = None) -> bool:
        """Upload dữ liệu từ bytes (không cần lưu file tạm)."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            if not self.ensure_bucket(bucket):
                return False
            bio = BytesIO(data)
            self.client.put_object(bucket, object_name, data=bio, length=len(data), content_type=content_type)
            logger.info(f"✅ Put bytes → s3://{bucket}/{object_name} ({len(data)} bytes)")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi put_bytes('{object_name}'): {e}")
            return False

    # ───────────────────────── Download/Delete ────────────────────────
    def download_to_file(self, object_name: str, local_path: str,
                         bucket_name: Optional[str] = None) -> bool:
        """Tải object về file local."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            self.client.fget_object(bucket, object_name, local_path)
            logger.info(f"✅ Downloaded s3://{bucket}/{object_name} → '{local_path}'")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi download_to_file('{object_name}'): {e}")
            return False

    def delete_object(self, object_name: str, bucket_name: Optional[str] = None) -> bool:
        """Xóa 1 object trong bucket."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            self.client.remove_object(bucket, object_name)
            logger.info(f"🗑️  Deleted s3://{bucket}/{object_name}")
            return True
        except Exception as e:
            logger.error(f"❌ Lỗi delete_object('{object_name}'): {e}")
            return False

    def object_exists(self, object_name: str, bucket_name: Optional[str] = None) -> bool:
        """Kiểm tra object có tồn tại không (dùng stat_object)."""
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return False
        bucket = bucket_name or self.bucket_name
        try:
            _ = self.client.stat_object(bucket, object_name)
            return True
        except Exception:
            return False

    # ───────────────────────── Presigned URL ──────────────────────────
    def get_presigned_get_url(self, object_name: str, expires: int = 3600,
                              bucket_name: Optional[str] = None) -> Optional[str]:
        """
        Tạo URL tạm (presigned) để tải xuống, expires tính bằng giây (mặc định 1h).
        """
        if not self.client:
            logger.error("❌ Chưa có kết nối MinIO")
            return None
        bucket = bucket_name or self.bucket_name
        try:
            url = self.client.presigned_get_object(bucket, object_name, expires=expires)
            logger.info(f"🔗 Presigned GET URL tạo thành công (expires={expires}s)")
            return url
        except Exception as e:
            logger.error(f"❌ Lỗi get_presigned_get_url('{object_name}'): {e}")
            return None


# ────────────────────────────── Demo usage ──────────────────────────────
def main():
    """Test nhanh với bucket mặc định (ENV MINIO_BUCKET hoặc 'data')."""
    print("🔌 TESTING MINIO CONNECTION")
    print("=" * 50)

    conn = MinIOConnection()  # dùng ENV hoặc mặc định: 127.0.0.1:9000, admin/admin123

    if conn.connect():
        conn.test_connection()

        # Đảm bảo bucket tồn tại
        if conn.ensure_bucket():
            # Liệt kê objects
            conn.list_objects(prefix="")

            # Ví dụ upload file:
            # conn.upload_file("README.md", "samples/README.md", content_type="text/markdown")

            # Ví dụ put bytes:
            # conn.put_bytes(b"hello world", "samples/hello.txt", "text/plain")

            # Ví dụ presigned URL:
            # url = conn.get_presigned_get_url("samples/hello.txt", expires=600)
            # print("Presigned:", url)
    else:
        print("❌ Không thể kết nối tới MinIO server")
        print("📋 Kiểm tra: server chạy? endpoint=127.0.0.1:9000? access_key/secret_key đúng?")


if __name__ == "__main__":
    main()
