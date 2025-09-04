import pandas as pd
from pymilvus import connections, utility, Collection
import requests
import json
import os

# --- Jina Embeddings API Key ---
JINA_API_KEY = os.getenv("JINA_API_KEY", "YOUR_JINA_API_KEY") 
JINA_EMBEDDING_URL = "https://api.jina.ai/v1/embeddings"

def get_jina_embedding(texts):
    """
    Tạo embeddings cho danh sách các chuỗi sử dụng Jina Embeddings API.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {JINA_API_KEY}"
    }
    data = {
        "input": texts,
        "model": "jina-embeddings-v3"
    }
    response = requests.post(JINA_EMBEDDING_URL, headers=headers, json=data)
    response.raise_for_status()
    return [d['embedding'] for d in response.json()['data']]

# --- Cấu hình kết nối Milvus ---
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = "movie_plots_jina_500"

print(f"Đang kết nối tới Milvus tại {MILVUS_HOST}:{MILVUS_PORT}...")
connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
print("Đã kết nối thành công tới Milvus.")

# Kiểm tra xem collection có tồn tại không
if not utility.has_collection(COLLECTION_NAME):
    print(f"Lỗi: Collection '{COLLECTION_NAME}' không tồn tại. Vui lòng chạy script seed dữ liệu trước.")
    exit()

# Tải collection
collection = Collection(COLLECTION_NAME)
collection.load()
print(f"Collection '{COLLECTION_NAME}' đã được tải vào bộ nhớ và sẵn sàng tìm kiếm.")


# --- Thực hiện truy vấn tìm kiếm ---
print("\n--- Thực hiện truy vấn tìm kiếm ---")

# Câu truy vấn của bạn
search_query = "film where wife goes to a ball, man tries to drug her, rescued by a robber" # <--- THAY ĐỔI CÂU TRUY VẤN CỦA BẠN TẠI ĐÂY!

# Tạo embedding cho câu truy vấn
print(f"Đang tạo embedding cho truy vấn: '{search_query}'...")
query_embedding = get_jina_embedding([search_query])[0]
print("Đã tạo embedding cho truy vấn.")

# Các tham số tìm kiếm
search_params = {
    "metric_type": "COSINE",  # Đảm bảo khớp với loại metric bạn đã dùng khi tạo index
    "params": {"nprobe": 10}  # nprobe cần thiết cho IVF_FLAT, có thể điều chỉnh
}

# Số lượng kết quả bạn muốn nhận
TOP_K = 5 

print(f"Đang tìm kiếm {TOP_K} bộ phim tương tự cho: '{search_query}'")

# Thực hiện tìm kiếm
search_results = collection.search(
    data=[query_embedding],
    anns_field="plot_embedding", # Tên trường vector bạn đã định nghĩa
    param=search_params,
    limit=TOP_K,
    output_fields=["title", "genre", "plot", "poster_url"] # Các trường bạn muốn lấy về
)

# In kết quả
print(f"\n--- Kết quả tìm kiếm cho truy vấn '{search_query}': ---")
for i, hits in enumerate(search_results):
    if not hits:
        print("Không tìm thấy kết quả nào.")
        break
    for hit_idx, hit in enumerate(hits):
        print(f"\n  #{hit_idx + 1} Kết quả:")
        print(f"  ID: {hit.id}")
        print(f"  Score (Cosine Similarity): {hit.score:.4f}") # Cosine similarity càng gần 1 càng giống
        print(f"  Title: {hit.entity.get('title')}")
        print(f"  Genre: {hit.entity.get('genre')}")
        # Đảm bảo plot không phải None và cắt bớt nếu quá dài
        plot_content = hit.entity.get('plot')
        print(f"  Plot: {plot_content[:200]}..." if len(plot_content) > 200 else plot_content) 
        print(f"  Poster URL: {hit.entity.get('poster_url')}")
        print("-" * 40) # Dòng phân cách dài hơn

print("\nTruy vấn tìm kiếm hoàn tất.")

# Giải phóng collection khỏi bộ nhớ sau khi hoàn thành
collection.release()
print(f"Collection '{COLLECTION_NAME}' đã được giải phóng khỏi bộ nhớ.")