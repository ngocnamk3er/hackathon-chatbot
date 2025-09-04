import pandas as pd
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import requests
import json
import os
import io # Thêm thư viện io để đọc chuỗi như một file

# Jina Embeddings API Key (thay thế bằng khóa API của bạn)
JINA_API_KEY = os.getenv("JINA_API_KEY", "YOUR_JINA_API_KEY") 
JINA_EMBEDDING_URL = "https://api.jina.ai/v1/embeddings"

def get_jina_embedding(texts):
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

# --- Thay đổi ở đây để đọc từ file CSV ---
CSV_FILE_PATH = "data/Movie_combined.csv" # Đặt tên file CSV của bạn ở đây

try:
    df_full = pd.read_csv(CSV_FILE_PATH)
    print(f"Đã đọc thành công dữ liệu từ file '{CSV_FILE_PATH}'.")
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file '{CSV_FILE_PATH}'. Vui lòng đảm bảo file nằm trong cùng thư mục hoặc cung cấp đường dẫn đầy đủ.")
    exit() # Thoát nếu không tìm thấy file
# ----------------------------------------

df = df_full.head(500)
# Tạo embeddings cho trường 'Plot'
plots = df['Plot'].tolist()
# Xử lý các giá trị NaN trong cột 'Plot'
plots = [str(p) if pd.notna(p) else "" for p in plots]
# plots = [p if len(p) < 8192 else p[:8191] for p in plots]

plot_embeddings = get_jina_embedding(plots)

df['Plot'] = df['Plot'].apply(lambda x: str(x)[:8191] if pd.notna(x) else "")

# Kích thước vector của jina-embeddings-v3-english là 512
DIM = len(plot_embeddings[0]) 
if DIM == 0:
    raise ValueError("Jina embeddings returned an empty vector. Please check your API key and input.")


# Cấu hình kết nối Milvus
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
COLLECTION_NAME = "movie_plots_jina_500"

connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)

# Định nghĩa schema cho collection
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
    FieldSchema(name="genre", dtype=DataType.VARCHAR, max_length=128),
    FieldSchema(name="plot", dtype=DataType.VARCHAR, max_length=8192),
    FieldSchema(name="poster_url", dtype=DataType.VARCHAR, max_length=512),
    FieldSchema(name="plot_embedding", dtype=DataType.FLOAT_VECTOR, dim=DIM)
]
schema = CollectionSchema(fields, description="Movie plot embeddings with Jina v3")

# Tạo collection nếu nó chưa tồn tại
if utility.has_collection(COLLECTION_NAME):
    utility.drop_collection(COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}' đã tồn tại, đang xóa và tạo lại.")

collection = Collection(COLLECTION_NAME, schema)

# Chuẩn bị dữ liệu để chèn
# Đảm bảo cột Poster có thể chứa NaN và được xử lý thành chuỗi rỗng nếu cần.
df['Poster'] = df['Poster'].fillna('') 
entities = [
    df['Title'].tolist(),
    df['Genre'].tolist(),
    df['Plot'].tolist(),
    df['Poster'].tolist(),
    plot_embeddings
]

# Chèn dữ liệu
insert_result = collection.insert(entities)
print(f"Số lượng thực thể được chèn: {insert_result.insert_count}")

# Tạo index và tải collection vào bộ nhớ:
index_params = {
    "metric_type": "COSINE",  # Hoặc "L2"
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128}
}
collection.create_index(field_name="plot_embedding", index_params=index_params)

# Tải collection vào bộ nhớ để tìm kiếm
collection.load()
print(f"Collection '{COLLECTION_NAME}' đã được tải vào bộ nhớ và sẵn sàng tìm kiếm.")

print("\nDữ liệu đã được seed thành công vào Milvus!")






