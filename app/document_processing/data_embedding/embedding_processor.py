# modules/rag_module/data_embedding/embedding_processor.py
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Iterable, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class VietnameseEmbeddingProcessor:
    """
    Embedding processor cho tiếng Việt:
    - Hỗ trợ .md (coi như 1 chunk) và .json (list hoặc {"chunks":[...]}).
    - Encode theo batch, float32, có _id/metadata chuẩn hoá để đẩy Mongo dễ dàng.
    """

    def __init__(
        self,
        model_name: str = "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base",
        device: Optional[str] = None,
        batch_size: int = 32,
        normalize_embeddings: bool = False,  # để True nếu bạn muốn chuẩn hoá vector
        dtype: str = "float32",
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)
        self.normalize = bool(normalize_embeddings)
        self.dtype = np.float32 if dtype == "float32" else np.float64

        # load model
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model_name = model_name
        # suy ra embedding dim bằng encode mẫu
        _probe = self.model.encode(["probe"], convert_to_numpy=True)
        self.embedding_dim = int(_probe.shape[-1])

        print(f"✅ Loaded embedding model: {model_name} ({self.embedding_dim} dim) on {self.device}")

    # ------------------------- IO helpers -------------------------

    def _ensure_list_of_chunks(self, obj: Any, fallback_name: str) -> List[Dict[str, Any]]:
        """
        Chuẩn hoá dữ liệu đầu vào thành list[dict] có 'content' và 'metadata'.
        """
        if isinstance(obj, dict) and "chunks" in obj:
            obj = obj["chunks"]

        if not isinstance(obj, list):
            raise ValueError("JSON must be a list of chunks or an object with key 'chunks'.")

        norm: List[Dict[str, Any]] = []
        for i, raw in enumerate(obj):
            # mỗi item ít nhất phải có content
            content = (raw.get("content") if isinstance(raw, dict) else None) or ""
            content = str(content)

            meta = raw.get("metadata", {}) if isinstance(raw, dict) else {}
            if not isinstance(meta, dict):
                meta = {}

            # điền mặc định
            meta.setdefault("source_file", fallback_name)
            meta.setdefault("chunk_index", i)

            # copy các field khác (nếu có)
            doc: Dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
            doc["content"] = content
            doc["metadata"] = meta

            norm.append(doc)
        return norm

    def load_chunks(self, file_path: str) -> List[Dict[str, Any]]:
        """
        - .md: đọc toàn bộ thành 1 chunk
        - .json: đọc list/{"chunks":[...]} và chuẩn hoá
        """
        p = Path(file_path)
        if p.suffix.lower() == ".md":
            print(f"📖 Reading Markdown file: {p}")
            text = p.read_text(encoding="utf-8")
            return [{"content": text, "metadata": {"source_file": p.name, "chunk_index": 0}}]

        if p.suffix.lower() == ".json":
            print(f"📄 Reading JSON file: {p}")
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return self._ensure_list_of_chunks(data, fallback_name=p.name)

        raise ValueError(f"Unsupported file type: {p.suffix}. Only .md and .json are supported.")

    def save_chunks(self, chunks: List[Dict[str, Any]], output_path: str) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

    # ------------------------- ID helpers -------------------------

    @staticmethod
    def _stable_id(source_file: str, chunk_index: int) -> str:
        """
        Tạo _id ổn định từ (source_file, chunk_index) để upsert Mongo.
        """
        base = f"{source_file}::{chunk_index}"
        return "chunk_" + hashlib.sha1(base.encode("utf-8")).hexdigest()[:20]

    # ------------------------- Embedding core -------------------------

    def _encode_batch(self, texts: Iterable[str]) -> np.ndarray:
        vecs = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        # đảm bảo float32 để giảm kích thước
        vecs = vecs.astype(self.dtype, copy=False)
        return vecs

    def run(
        self,
        file_path: str,
        save_results: bool = False,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Đọc chunk -> encode theo batch -> gắn embedding + metadata đầy đủ.
        Trả về thống kê + (tuỳ chọn) lưu file JSON đã embed.
        """
        chunks = self.load_chunks(file_path)
        total = len(chunks)
        print(f"🧠 Processing {total} chunks...")

        # Chuẩn hoá nội dung
        texts: List[str] = []
        for i, ch in enumerate(chunks):
            content = (ch.get("content") or "").strip()
            if "metadata" not in ch or not isinstance(ch["metadata"], dict):
                ch["metadata"] = {}
            ch["metadata"].setdefault("source_file", Path(file_path).name)
            ch["metadata"].setdefault("chunk_index", i)
            # META thêm thông tin model
            ch["metadata"]["embedding_model"] = self.model_name
            ch["metadata"]["embedding_dim"] = self.embedding_dim
            ch["metadata"]["device"] = self.device

            # tạo ID ổn định (nếu chưa có)
            if not ch.get("_id"):
                ch_id = self._stable_id(ch["metadata"]["source_file"], ch["metadata"]["chunk_index"])
                ch["_id"] = ch_id
            ch["chunk_id"] = ch.get("chunk_id", ch["_id"])

            texts.append(content)

        # Encode theo batch
        embeddings: List[np.ndarray] = []
        successful = 0
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                vecs = self._encode_batch(batch)
                embeddings.append(vecs)
                successful += len(batch)
            except Exception as e:
                # đánh dấu những item lỗi = vector rỗng
                print(f"❌ Error embedding batch {start}-{start+len(batch)-1}: {e}")
                embeddings.append(np.zeros((len(batch), self.embedding_dim), dtype=self.dtype))

        if embeddings:
            all_vecs = np.vstack(embeddings)
        else:
            all_vecs = np.zeros((0, self.embedding_dim), dtype=self.dtype)

        # Gắn vào từng chunk
        for i, ch in enumerate(chunks):
            emb = all_vecs[i] if i < len(all_vecs) else np.zeros((self.embedding_dim,), dtype=self.dtype)
            # chuyển sang list (JSON serializable)
            ch["embedding"] = emb.tolist()
            ch.setdefault("token_count", len((ch.get("content") or "").split()))
            ch.setdefault("method", "hybrid_sentence_aware")
            # để thuận tiện kiểm tra nhanh sau này
            ch.setdefault("retrieved_from", "embedding_processor")

        print(f"✅ Completed: {successful}/{total} chunks embedded successfully")

        # Lưu file nếu cần
        if save_results:
            output_dir = Path("embedding_output")
            out_path = (Path(output_path) if output_path else output_dir / f"{Path(file_path).stem}_embedded.json")
            # nếu truyền tên file trần → cũng lưu trong embedding_output cho gọn
            if not out_path.parent.exists() or out_path.parent == Path("."):
                out_path = output_dir / Path(out_path.name)
            self.save_chunks(chunks, str(out_path))
            print(f"💾 Saved embedded chunks to: {out_path}")
        else:
            print("⚠️ Results not saved (save_results=False)")

        return {
            "statistics": {
                "total_chunks": total,
                "successful_embeddings": successful,
                "embedding_dim": self.embedding_dim,
            },
            "chunks": chunks,
        }
