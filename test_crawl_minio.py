# -*- coding: utf-8 -*-
import os, re, sys, time, uuid, pathlib, mimetypes
from urllib.parse import urlparse
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from minio import Minio
from minio.error import S3Error

# Optional: chuyển HTML -> Markdown
try:
    import html2text
    H2T = html2text.HTML2Text()
    H2T.ignore_images = False
    H2T.ignore_links = False
    H2T.body_width = 0
except Exception:
    H2T = None

# Fallback: trafilatura để “lột” nội dung khi selector fail
try:
    import trafilatura
except Exception:
    trafilatura = None

# -------- MinIO env --------
from dotenv import load_dotenv
load_dotenv()
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_SECURE    = os.getenv("MINIO_SECURE", "false").lower() == "true"
MINIO_BUCKET    = os.getenv("MINIO_BUCKET", "data")

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/123 Safari/537.36")

def slugify(text: str, max_len=90) -> str:
    text = re.sub(r"\s+", "-", (text or "").strip())
    text = re.sub(r"[^\w\-\._áàạảãăắằặẳẵâấầậẩẫéèẹẻẽêếềệểễíìịỉĩóòọỏõôốồộổỗơớờợởỡúùụủũưứừựửữýỳỵỷỹđ]", "", text, flags=re.UNICODE)
    text = re.sub(r"-{2,}", "-", text)
    s = text[:max_len].strip("-").lower()
    return s or f"page-{uuid.uuid4().hex[:8]}"

def fetch_html(url: str) -> str:
    r = requests.get(
        url,
        headers={
            "User-Agent": UA,
            "Accept-Language": "vi-VN,vi;q=0.9",
            "Referer": "https://www.google.com/"
        },
        timeout=(15, 90)
    )
    r.raise_for_status()
    return r.text

def clean_dom_soft(soup: BeautifulSoup):
    # chỉ loại script/style/iframe/ads rõ ràng, KHÔNG xóa div rỗng
    for t in soup(["script", "style", "noscript", "iframe"]):
        t.decompose()
    kill = [
        ".header", ".footer", ".navbar", ".breadcrumb",
        ".ads", ".advert", ".ad-wrapper", ".ad-container",
        ".social", ".share", ".comments", ".related"
    ]
    for sel in kill:
        for el in soup.select(sel):
            el.decompose()

def select_loigiaihay_main(soup: BeautifulSoup):
    """
    Các selector thực tế trên loigiaihay.com (thường là .entry-content):
    Dự phòng thêm nhiều biến thể để “bắt” đúng khối bài giải.
    """
    candidates = [
        "article .entry-content",
        ".entry-content",
        "article .post-content",
        ".post-content",
        "article .content-post",
        ".content-post",
        "#main .entry-content",
        "#content .entry-content",
        "article",
        "main",
        "#main",
        "#content",
    ]
    for sel in candidates:
        el = soup.select_one(sel)
        if el and el.get_text(strip=True):
            return el
    # fallback: block dài nhất
    best, best_len = None, 0
    for el in soup.find_all(["article", "main", "section", "div"]):
        text = el.get_text(" ", strip=True)
        if len(text) > best_len:
            best, best_len = el, len(text)
    return best or soup.body or soup

def to_markdown(title: str, url: str, content_html: str) -> str:
    if H2T:
        body = H2T.handle(content_html)
    else:
        # nếu thiếu html2text, lấy plain text
        body = BeautifulSoup(content_html, "html.parser").get_text("\n", strip=True)

    header = [
        f"# {title or 'Trang không tiêu đề'}", "",
        f"- Source: {url}",
        f"- Fetched at: {datetime.now().isoformat(timespec='seconds')}",
        "", "---", ""
    ]
    return "\n".join(header) + body

def extract_content(url: str, html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string.strip() if soup.title and soup.title.string else "")

    clean_dom_soft(soup)
    main = select_loigiaihay_main(soup)
    content_html = str(main)

    # nếu nghi ngờ thiếu nội dung (quá ngắn), dùng trafilatura làm cứu cánh
    text_len = len(main.get_text(" ", strip=True))
    if text_len < 800 and trafilatura:
        extracted_md = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            include_images=True,
            favor_recall=True,
            output_format="markdown",
            url=url
        )
        if extracted_md and len(extracted_md) > text_len:
            # bọc header cho đồng nhất
            header = [
                f"# {title or 'Trang không tiêu đề'}", "",
                f"- Source: {url}",
                f"- Fetched at: {datetime.now().isoformat(timespec='seconds')}",
                "", "---", ""
            ]
            return "\n".join(header) + extracted_md

    return to_markdown(title, url, content_html)

def ensure_bucket(client: Minio, bucket: str):
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)

def upload_text_to_minio(text: str, bucket: str, object_name: str, client: Minio):
    import tempfile
    with tempfile.NamedTemporaryFile("w+", delete=False, encoding="utf-8", suffix=".md") as f:
        f.write(text)
        tmp_path = f.name
    client.fput_object(bucket, object_name, tmp_path, content_type="text/markdown; charset=utf-8")
    os.remove(tmp_path)

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_crawl_minio.py <URL> [object_name]")
        sys.exit(1)
    url = sys.argv[1].strip()
    custom_name = sys.argv[2].strip() if len(sys.argv) >= 3 else None

    html = fetch_html(url)
    md = extract_content(url, html)

    base = custom_name or slugify(urlparse(url).path or "loigiaihay")
    object_name = f"{base}-{int(time.time())}.md"

    client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY,
                   secret_key=MINIO_SECRET_KEY, secure=MINIO_SECURE)
    try:
        ensure_bucket(client, MINIO_BUCKET)
        print(f"✓ Bucket: {MINIO_BUCKET}")
        print(f"⇡ Upload: s3://{MINIO_BUCKET}/{object_name}")
        upload_text_to_minio(md, MINIO_BUCKET, object_name, client)
        print("✓ Upload success")
        url_signed = client.presigned_get_object(MINIO_BUCKET, object_name)
        print("🔗 Presigned:", url_signed)
    except S3Error as e:
        print("MinIO error:", e); sys.exit(2)
    except Exception as e:
        print("Unexpected:", e); sys.exit(3)

if __name__ == "__main__":
    main()
