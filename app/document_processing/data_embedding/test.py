# test.py
from modules.rag_module.data_embedding.embedding_processor import VietnameseEmbeddingProcessor
# hoặc: from embedding_processor import VietnameseEmbeddingProcessor  (nếu file ở cùng thư mục)

processor = VietnameseEmbeddingProcessor(
    # bạn có thể đổi batch_size, normalize_embeddings nếu muốn
    batch_size=32,
    normalize_embeddings=False,
)

# File đầu vào có thể là .md hoặc .json (list chunks)
chunks_file = "../documents_processing/processing_output/CD1_B1_HE_PHUONG_TRINH_BAC_NHAT_BA_AN_VA_UNG_DUNG_122cd_result.md"
result = processor.run(chunks_file, save_results=True)  # sẽ lưu vào embedding_output/<tên>_embedded.json

print(result["statistics"])
